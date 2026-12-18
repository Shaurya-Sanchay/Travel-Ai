from collections import defaultdict, deque
from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
import threading
import time
import traceback
import uuid
import uvicorn

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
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
from src.geo.geocode import geocode_place
from src.graph.runner import run_travel_agent
from src.rag.retriever import warmup_rag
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

def _special_reply(message: str) -> str | None:
    """Return a configured custom reply before invoking the travel agent."""

    if re.search(r"\bvaibhavi\b", message, re.IGNORECASE):
        return "I love you"

    return None


@app.post("/api/travel")
async def travel_planner(request: Request, request_data: TravelRequest):
    credentials = get_credentials_for(_session_id(request))

    try:
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty."
                }
            )

        custom_answer = _special_reply(user_message)
        if custom_answer is not None:
            return JSONResponse(
                content={
                    "success": True,
                    "thread_id": request_data.thread_id or str(uuid.uuid4()),
                    "answer": custom_answer,
                    "flight_results": "",
                    "hotel_results": "",
                    "weather_results": "",
                    "guide_citations": [],
                    "itinerary": "",
                    "map_points": [],
                    "timings_ms": {},
                    "rl": None,
                    "llm_calls": 0,
                }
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
                "timings_ms": result.get("timings_ms", {}),
                "rl": result.get("rl"),
                "llm_calls": result["llm_calls"],
            }
        )

    except MissingCredentialsError as e:
        # The frontend turns this into a prompt to open Settings.
        return JSONResponse(
            status_code=428,
            content={
                "success": False,
                "error": str(e),
                "missing": e.missing,
            }
        )

    except Exception as e:
        print("ERROR:", e)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )



_geocode_lock = threading.Lock()
_geocode_requests: dict[str, deque[float]] = defaultdict(deque)


def _check_geocode_rate_limit(key: str) -> int | None:
    """Sliding-window rate limit per session/IP; returns retry-after seconds or None."""

    now = time.monotonic()
    limit = settings.GEOCODE_RATE_LIMIT_REQUESTS
    window = settings.GEOCODE_RATE_LIMIT_WINDOW_SECONDS

    with _geocode_lock:
        bucket = _geocode_requests[key]
        while bucket and now - bucket[0] >= window:
            bucket.popleft()

        if len(bucket) >= limit:
            retry_after = max(1, int(window - (now - bucket[0])) + 1)
            return retry_after

        bucket.append(now)
        return None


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

    hit = geocode_place(query, destination=destination)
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
