"""Nominatim / Photon geocoder with Redis caching."""

import logging
import threading
import time
from typing import Optional

import requests

from src.clients import cache
from src.clients.cache import cached
from src.config.settings import (
    CACHE_TTL_GEOCODE,
    GEOCODE_USER_AGENT,
    NOMINATIM_URL,
    PHOTON_URL,
)

logger = logging.getLogger(__name__)

_NOMINATIM_MIN_INTERVAL = 1.05
_nominatim_lock = threading.Lock()
_last_nominatim_call = 0.0
_REQUEST_TIMEOUT = 7


def _throttle_nominatim() -> None:
    """Respect Nominatim's 1 req/sec policy on uncached requests."""

    global _last_nominatim_call

    with _nominatim_lock:
        elapsed = time.monotonic() - _last_nominatim_call
        if elapsed < _NOMINATIM_MIN_INTERVAL:
            time.sleep(_NOMINATIM_MIN_INTERVAL - elapsed)
        _last_nominatim_call = time.monotonic()


def _nominatim_search(query: str) -> Optional[dict]:
    _throttle_nominatim()

    response = requests.get(
        NOMINATIM_URL,
        params={"q": query, "format": "jsonv2", "limit": 1, "addressdetails": 0},
        headers={"User-Agent": GEOCODE_USER_AGENT},
        timeout=_REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    results = response.json()

    if not results:
        return None

    top = results[0]
    lat = float(top["lat"])
    lng = float(top["lon"])

    return {
        "lat": lat,
        "lng": lng,
        "display_name": top.get("display_name") or query,
        "provider": "nominatim",
    }


def _photon_search(query: str) -> Optional[dict]:
    response = requests.get(
        PHOTON_URL,
        params={"q": query, "limit": 1},
        headers={"User-Agent": GEOCODE_USER_AGENT},
        timeout=_REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    features = (response.json() or {}).get("features") or []

    if not features:
        return None

    feature = features[0]
    coords = (feature.get("geometry") or {}).get("coordinates") or []
    if len(coords) < 2:
        return None

    props = feature.get("properties") or {}
    label_parts = [
        props.get("name"),
        props.get("city") or props.get("state"),
        props.get("country"),
    ]
    display_name = ", ".join(part for part in label_parts if part) or query

    return {
        "lat": float(coords[1]),
        "lng": float(coords[0]),
        "display_name": display_name,
        "provider": "photon",
    }


@cached(prefix="geo:place", ttl=CACHE_TTL_GEOCODE)
def _geocode_query_cached(normalized_query: str) -> Optional[dict]:
    """
    Query Nominatim first, falling back to Photon.

    Raises requests.RequestException only if every attempted provider failed
    due to transport/HTTP errors, so transient outages are not cached as None.
    """

    last_error: Optional[Exception] = None

    for provider_name, search_fn in (
        ("nominatim", _nominatim_search),
        ("photon", _photon_search),
    ):
        try:
            hit = search_fn(normalized_query)
            if hit is not None:
                return hit
            last_error = None
        except requests.RequestException as error:
            last_error = error
            logger.warning(
                "Geocoder %s failed for %r: %s",
                provider_name,
                normalized_query,
                error,
            )
        except (KeyError, TypeError, ValueError) as error:
            logger.warning(
                "Geocoder %s returned unexpected payload for %r: %s",
                provider_name,
                normalized_query,
                error,
            )

    if last_error is not None:
        raise last_error

    return None


def _build_query(name: str, destination: Optional[str]) -> str:
    clean_name = " ".join(name.split())
    clean_dest = " ".join(destination.split()) if destination else ""

    if not clean_dest or clean_dest.lower() in clean_name.lower():
        return clean_name

    return f"{clean_name}, {clean_dest}"


def get_cached_place(name: str, destination: Optional[str] = None) -> Optional[dict]:
    """Read a cached geocode entry without triggering an outbound HTTP call."""

    if not name or not name.strip():
        return None

    query = _build_query(name, destination)
    key = cache.build_key("geo:place", (query,), {})
    hit, value = cache._read(key)
    return value if hit and isinstance(value, dict) else None


def geocode_place(name: str, destination: Optional[str] = None) -> Optional[dict]:
    """
    Geocode a place name, biased to `destination` when provided.

    Returns {"lat", "lng", "display_name", "provider"} or None.
    """

    if not name or not name.strip():
        return None

    query = _build_query(name, destination)

    try:
        return _geocode_query_cached(query)
    except requests.RequestException:
        return None
