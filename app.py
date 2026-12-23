from collections import defaultdict, deque
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import queue
import threading
import time
import traceback
import uvicorn

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.api.sessions import (
    SESSION_COOKIE,
    SESSION_TTL_SECONDS,
    clear_credentials,
    get_credentials_for,
    new_session_id,
    store_credentials,
)
from src.api.validation import check_database_url, check_groq_api_key
from src.clients import cache
from src.config.session import (
    MissingCredentialsError,
    credential_status,
    use_credentials,
)
from src.config import settings
from src.config.settings import (
    COOKIE_SAMESITE,
    COOKIE_SECURE,
    CORS_ORIGINS,
    WARMUP_ON_STARTUP,
)
from src.geo.geocode import geocode_within_destination, get_geo_metrics
from src.graph.runner import run_travel_agent, stream_travel_agent
from src.rag.retriever import get_rag_metrics, warmup_rag
from src.rl.bandit import get_bandit, record_user_feedback

# This is to allow nested event loops for async calls in FastAPI
import nest_asyncio
nest_asyncio.apply()


BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if WARMUP_ON_STARTUP:
        threading.Thread(target=warmup_rag, name="rag-warmup", daemon=True).start()
    yield


app = FastAPI(
    title="TravelAI",
    description="LangGraph Multi-Agent Travel Planner with FastAPI Frontend",
    version="1.0.0",
    lifespan=lifespan,
)


# Only needed when the browser talks to this API on a different origin. With
# the Vercel rewrite the frontend is same-origin, so this stays inactive.
if CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )


app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR / "static")),
    name="static"
)


templates = Jinja2Templates(
    directory=str(FRONTEND_DIR / "templates")
)



class TravelRequest(BaseModel):
    message: str
    thread_id: str | None = None
    use_rag: bool = True


class FeedbackRequest(BaseModel):
    decision_id: str
    rating: int


class ConfigRequest(BaseModel):
    """
    None leaves a field untouched, "" clears it. Keys are held in server
    memory for this session only and are never echoed back.
    """

    groq_api_key: str | None = None
    database_url: str | None = None



def _session_id(request: Request) -> str | None:
    return request.cookies.get(SESSION_COOKIE)


def _set_session_cookie(response: Response, session_id: str) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        session_id,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite=COOKIE_SAMESITE,
        secure=COOKIE_SECURE,
    )



@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# =========================
# Credentials
# =========================

@app.get("/api/config")
async def read_config(request: Request):
    """What is configured, and where it came from. Never returns a secret."""

    credentials = get_credentials_for(_session_id(request))

    with use_credentials(credentials):
        return JSONResponse(content=credential_status())


@app.post("/api/config")
async def write_config(request: Request, body: ConfigRequest):
    """
    Store credentials for this browser session. Each supplied value is
    checked against the real service before being accepted.
    """

    session_id = _session_id(request) or new_session_id()

    errors = {}

    groq_key = (body.groq_api_key or "").strip()
    if groq_key:
        ok, detail = check_groq_api_key(groq_key)
        if not ok:
            errors["groq_api_key"] = detail

    database_url = (body.database_url or "").strip()
    if database_url:
        ok, detail = check_database_url(database_url)
        if not ok:
            errors["database_url"] = detail

    if errors:
        response = JSONResponse(
            status_code=400,
            content={"success": False, "errors": errors},
        )
        _set_session_cookie(response, session_id)
        return response

    credentials = store_credentials(
        session_id,
        groq_api_key=body.groq_api_key,
        database_url=body.database_url,
    )

    with use_credentials(credentials):
        payload = {"success": True, **credential_status()}

    response = JSONResponse(content=payload)
    _set_session_cookie(response, session_id)

    return response


@app.delete("/api/config")
async def reset_config(request: Request):
    """Drop session keys and fall back to whatever the server's .env has."""

    clear_credentials(_session_id(request))

    with use_credentials(None):
        return JSONResponse(content={"success": True, **credential_status()})


# =========================
# Planning
# =========================

def _is_rate_limit_error(error: Exception) -> bool:
    msg = str(error).lower()
    return "429" in msg or "rate_limit" in msg or "rate limit" in msg or "quota" in msg


def _travel_error_response(error: Exception) -> JSONResponse:
    if isinstance(error, MissingCredentialsError):
        return JSONResponse(
            status_code=428,
            content={"success": False, "error": str(error), "missing": error.missing},
        )
    if _is_rate_limit_error(error):
        return JSONResponse(
            status_code=429,
            content={
                "success": False,
                "error": "AI rate limit reached on the free Groq tier. Please wait ~30 seconds and try again.",
            },
        )
    print("ERROR:", error)
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"success": False, "error": str(error)})


@app.post("/api/travel")
async def travel_planner(request: Request, request_data: TravelRequest):
    credentials = get_credentials_for(_session_id(request))

    try:
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Message cannot be empty."},
            )
        if len(user_message) > settings.MAX_USER_MESSAGE_CHARS:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": f"Message too long (max {settings.MAX_USER_MESSAGE_CHARS} characters).",
                },
            )

        with use_credentials(credentials):
            result = run_travel_agent(
                user_input=user_message,
                thread_id=request_data.thread_id,
                use_rag=request_data.use_rag,
            )

        return JSONResponse(
            content={
                "success": True,
                "thread_id": result["thread_id"],
                "answer": result["answer"],
                "flight_results": result["flight_results"],
                "hotel_results": result["hotel_results"],
                "weather_results": result.get("weather_results", ""),
                "guide_citations": result.get("guide_citations", []),
                "itinerary": result["itinerary"],
                "map_points": result.get("map_points", []),
                "pending_stops": result.get("pending_stops", []),
                "timings_ms": result.get("timings_ms", {}),
                "rl": result.get("rl"),
                "is_followup": result.get("is_followup", False),
                "llm_calls": result["llm_calls"],
            }
        )

    except Exception as e:
        return _travel_error_response(e)


@app.post("/api/travel/stream")
async def travel_planner_stream(request: Request, request_data: TravelRequest):
    """Stream per-node progress events (SSE) followed by the final plan payload."""

    credentials = get_credentials_for(_session_id(request))
    user_message = request_data.message.strip()

    if not user_message:
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "Message cannot be empty."},
        )
    if len(user_message) > settings.MAX_USER_MESSAGE_CHARS:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": f"Message too long (max {settings.MAX_USER_MESSAGE_CHARS} characters).",
            },
        )

    def event_stream():
        events: queue.Queue = queue.Queue()

        def worker():
            try:
                with use_credentials(credentials):
                    for event_type, payload in stream_travel_agent(
                        user_input=user_message,
                        thread_id=request_data.thread_id,
                        use_rag=request_data.use_rag,
                    ):
                        if event_type == "result":
                            body = {"type": "result", "success": True, **payload}
                        else:
                            body = {"type": event_type, **payload}
                        events.put(body)
            except MissingCredentialsError as err:
                events.put(
                    {
                        "type": "error",
                        "status": 428,
                        "success": False,
                        "error": str(err),
                        "missing": err.missing,
                    }
                )
            except Exception as err:
                status_code = 429 if _is_rate_limit_error(err) else 500
                msg = (
                    "AI rate limit reached on the free Groq tier. Please wait ~30 seconds and try again."
                    if status_code == 429
                    else str(err)
                )
                events.put({"type": "error", "status": status_code, "success": False, "error": msg})
            finally:
                events.put(None)

        threading.Thread(target=worker, name="travel-sse-worker", daemon=True).start()

        while True:
            try:
                item = events.get(timeout=8.0)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if item is None:
                break
            yield f"data: {json.dumps(item, default=str)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )



_rate_lock = threading.Lock()
_geocode_requests: dict[str, deque[float]] = defaultdict(deque)
_feedback_requests: dict[str, deque[float]] = defaultdict(deque)


def _check_rate_limit(
    buckets: dict[str, deque[float]],
    key: str,
    limit: int,
    window: int,
) -> int | None:
    """Sliding-window rate limit per session/IP; returns retry-after seconds or None."""

    now = time.monotonic()

    with _rate_lock:
        bucket = buckets[key]
        while bucket and now - bucket[0] >= window:
            bucket.popleft()

        if len(bucket) >= limit:
            return max(1, int(window - (now - bucket[0])) + 1)

        bucket.append(now)
        return None


def _check_geocode_rate_limit(key: str) -> int | None:
    return _check_rate_limit(
        _geocode_requests,
        key,
        settings.GEOCODE_RATE_LIMIT_REQUESTS,
        settings.GEOCODE_RATE_LIMIT_WINDOW_SECONDS,
    )


def _client_rate_key(request: Request) -> str:
    """Identify caller by session cookie, forwarded client IP (behind Vercel/Render proxy), or socket host."""

    sid = _session_id(request)
    if sid:
        return sid

    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return f"ip:{first_ip}"

    real_ip = request.headers.get("x-real-ip", "").strip()
    if real_ip:
        return f"ip:{real_ip}"

    client_ip = request.client.host if request.client else "anonymous"
    return f"ip:{client_ip}"


@app.get("/api/geocode")
async def geocode_endpoint(request: Request, q: str = "", destination: str | None = None):
    """Rate-limited geocoding endpoint backed by Nominatim/Photon + Redis cache."""

    query = q.strip()
    if not query:
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "Query parameter 'q' cannot be empty."},
        )

    rate_key = _client_rate_key(request)
    retry_after = _check_geocode_rate_limit(rate_key)
    if retry_after is not None:
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(retry_after)},
            content={
                "success": False,
                "error": "Geocoding rate limit exceeded. Please wait before retrying.",
            },
        )

    hit = geocode_within_destination(query, destination=destination)
    return JSONResponse(
        content={
            "success": True,
            "query": query,
            "destination": destination,
            "result": hit,
        }
    )


@app.post("/api/feedback")
async def submit_feedback(request: Request, body: FeedbackRequest):
    """Record explicit 👍 (+1) or 👎 (-1) feedback into the LinUCB retrieval bandit."""

    rate_key = _client_rate_key(request)
    retry_after = _check_rate_limit(
        _feedback_requests,
        rate_key,
        settings.FEEDBACK_RATE_LIMIT_REQUESTS,
        settings.FEEDBACK_RATE_LIMIT_WINDOW_SECONDS,
    )
    if retry_after is not None:
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(retry_after)},
            content={
                "success": False,
                "error": "Feedback rate limit exceeded. Please wait before retrying.",
            },
        )

    credentials = get_credentials_for(_session_id(request))
    with use_credentials(credentials):
        try:
            outcome = record_user_feedback(body.decision_id.strip(), body.rating)
        except ValueError as err:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": str(err)},
            )
        except KeyError as err:
            return JSONResponse(
                status_code=404,
                content={"success": False, "error": str(err)},
            )

    return JSONResponse(content={"success": True, **outcome})


@app.get("/api/rl/stats")
async def rl_stats(request: Request):
    """Inspect current LinUCB retrieval arm pull counts and mean rewards."""

    credentials = get_credentials_for(_session_id(request))
    with use_credentials(credentials):
        return JSONResponse(content=get_bandit().stats())


@app.get("/api/monitor")
async def monitor_metrics(request: Request):
    """Live telemetry covering RAG calibration, geocoding providers, bandit pulls, and benchmark baseline."""

    _ = request
    return JSONResponse(
        content={
            "rag": get_rag_metrics(),
            "geo": get_geo_metrics(),
            "bandit": get_bandit().stats(),
            "cache": cache.status(),
            "eval_baseline": {
                "dataset": "n=70 (30 in-KB, 10 out-of-KB, 15 cal + 15 held-out test negatives)",
                "hybrid_rrf": {
                    "hit_at_5": 1.0,
                    "mrr_at_5": 0.9667,
                    "mean_latency_ms": 15.11,
                    "dense_threshold": 0.62,
                    "in_kb_kept_rate": 0.9667,
                    "cal_neg_rejected_rate": 0.9333,
                    "test_neg_rejected_rate": 1.0,
                },
                "reranker_comparison": {
                    "mrr_at_5": 0.9278,
                    "mean_latency_ms": 659.29,
                    "offline_rss_mb": 694.91,
                    "status": "disabled_in_prod",
                },
                "docker_memory_mib": {"idle": 360.8, "in_kb_trip": 297.0, "ondemand_kb_trip": 494.3},
            },
        }
    )


@app.head("/", include_in_schema=False)
async def home_head():
    """Hosting platforms probe with HEAD to detect an open port."""

    return Response(status_code=200)


@app.api_route("/health", methods=["GET", "HEAD"])
async def health_check(request: Request):
    credentials = get_credentials_for(_session_id(request))

    with use_credentials(credentials):
        status = credential_status()

    return {
        "status": "ok",
        "message": "AI Travel Planner API is running",
        "ready": status["ready"],
        "missing": status["missing"],
        "cache": cache.status(),
    }


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})



if __name__ == "__main__":
    # Defaults suit local development. In Docker, HOST is set to 0.0.0.0
    # so the port is reachable from outside the container.
    uvicorn.run(
        "app:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "true").lower() not in ("false", "0", "no")
    )
