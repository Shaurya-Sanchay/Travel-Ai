"""Nominatim / Photon geocoder with Redis caching and city-radius validation."""

import logging
import math
import threading
import time
from typing import Optional

import requests

from src.clients import cache
from src.clients.cache import cached
from src.config import settings
from src.config.settings import (
    ARCGIS_GEOCODE_URL,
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

_geo_metrics_lock = threading.Lock()
_geo_counters = {
    "lookups": 0,
    "nominatim_hits": 0,
    "photon_hits": 0,
    "arcgis_hits": 0,
    "radius_rejections": 0,
    "misses": 0,
}


def _bump_geo(field: str) -> None:
    with _geo_metrics_lock:
        _geo_counters[field] = _geo_counters.get(field, 0) + 1


def get_geo_metrics() -> dict:
    """Return geocoder provider hit counts and out-of-radius rejections."""

    with _geo_metrics_lock:
        return {**dict(_geo_counters), "max_radius_km": settings.GEOCODE_MAX_RADIUS_KM}


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance between two coordinates in kilometers."""

    r_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)

    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return 2 * r_km * math.atan2(math.sqrt(a), math.sqrt(1 - a))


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
        params={"q": query, "format": "jsonv2", "limit": 5, "addressdetails": 0},
        headers={"User-Agent": GEOCODE_USER_AGENT},
        timeout=_REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    results = response.json()

    if not results:
        return None

    candidates = [
        {
            "lat": float(row["lat"]),
            "lng": float(row["lon"]),
            "display_name": row.get("display_name") or query,
            "provider": "nominatim",
        }
        for row in results
        if "lat" in row and "lon" in row
    ]
    if not candidates:
        return None
    primary = dict(candidates[0])
    if len(candidates) > 1:
        primary["candidates"] = candidates
    return primary


def _arcgis_search(query: str) -> Optional[dict]:
    response = requests.get(
        ARCGIS_GEOCODE_URL,
        params={"SingleLine": query, "f": "pjson", "maxLocations": 5},
        headers={"User-Agent": GEOCODE_USER_AGENT},
        timeout=_REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    rows = (response.json() or {}).get("candidates") or []
    candidates: list[dict] = []
    for row in rows:
        loc = row.get("location") or {}
        if "x" not in loc or "y" not in loc:
            continue
        candidates.append(
            {
                "lat": float(loc["y"]),
                "lng": float(loc["x"]),
                "display_name": row.get("address") or query,
                "provider": "arcgis",
            }
        )
    if not candidates:
        return None
    primary = dict(candidates[0])
    if len(candidates) > 1:
        primary["candidates"] = candidates
    return primary


def _photon_search(query: str) -> Optional[dict]:
    response = requests.get(
        PHOTON_URL,
        params={"q": query, "limit": 5},
        headers={"User-Agent": GEOCODE_USER_AGENT},
        timeout=_REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    features = (response.json() or {}).get("features") or []

    if not features:
        return None

    candidates: list[dict] = []
    for feature in features:
        coords = (feature.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        props = feature.get("properties") or {}
        label_parts = [
            props.get("name"),
            props.get("city") or props.get("state"),
            props.get("country"),
        ]
        display_name = ", ".join(part for part in label_parts if part) or query
        candidates.append(
            {
                "lat": float(coords[1]),
                "lng": float(coords[0]),
                "display_name": display_name,
                "provider": "photon",
            }
        )

    if not candidates:
        return None
    primary = dict(candidates[0])
    if len(candidates) > 1:
        primary["candidates"] = candidates
    return primary


def _arcgis_search(query: str) -> Optional[dict]:
    response = requests.get(
        ARCGIS_GEOCODE_URL,
        params={"SingleLine": query, "f": "pjson", "maxLocations": 5},
        headers={"User-Agent": GEOCODE_USER_AGENT},
        timeout=_REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    rows = (response.json() or {}).get("candidates") or []
    candidates: list[dict] = []
    for row in rows:
        loc = row.get("location") or {}
        if "x" not in loc or "y" not in loc:
            continue
        candidates.append(
            {
                "lat": float(loc["y"]),
                "lng": float(loc["x"]),
                "display_name": row.get("address") or query,
                "provider": "arcgis",
            }
        )
    if not candidates:
        return None
    primary = dict(candidates[0])
    if len(candidates) > 1:
        primary["candidates"] = candidates
    return primary


def _strip_candidates(hit: Optional[dict]) -> Optional[dict]:
    if hit is None:
        return None
    return {
        "lat": float(hit["lat"]),
        "lng": float(hit["lng"]),
        "display_name": hit.get("display_name", ""),
        "provider": hit.get("provider", "nominatim"),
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
        ("arcgis", _arcgis_search),
    ):
        try:
            hit = search_fn(normalized_query)
            if hit is not None:
                _bump_geo(f"{provider_name}_hits")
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
    return _strip_candidates(value) if hit and isinstance(value, dict) else None


def geocode_place(name: str, destination: Optional[str] = None) -> Optional[dict]:
    """
    Geocode a place name, biased to `destination` when provided.

    Returns {"lat", "lng", "display_name", "provider"} or None.
    """

    if not name or not name.strip():
        return None

    query = _build_query(name, destination)

    try:
        return _strip_candidates(_geocode_query_cached(query))
    except requests.RequestException:
        return None


def geocode_within_destination(
    name: str,
    destination: Optional[str] = None,
    max_radius_km: Optional[float] = None,
) -> Optional[dict]:
    """
    Geocode `name` and reject off-continent outliers farther than `max_radius_km`
    from `destination` when `destination` resolves cleanly.
    """

    if not name or not name.strip():
        return None

    _bump_geo("lookups")
    radius = settings.GEOCODE_MAX_RADIUS_KM if max_radius_km is None else float(max_radius_km)
    query = _build_query(name, destination)

    try:
        raw_hit = _geocode_query_cached(query)
    except requests.RequestException:
        _bump_geo("misses")
        return None

    if not raw_hit:
        _bump_geo("misses")
        return None

    if not destination or not destination.strip():
        return _strip_candidates(raw_hit)

    dest_coords = geocode_place(destination)
    if dest_coords is None:
        return _strip_candidates(raw_hit)

    candidates = raw_hit.get("candidates") or [raw_hit]
    for cand in candidates:
        dist = haversine_km(dest_coords["lat"], dest_coords["lng"], float(cand["lat"]), float(cand["lng"]))
        if dist <= radius:
            return _strip_candidates(cand)

    _bump_geo("radius_rejections")
    logger.info(
        "Rejected out-of-radius geocode hit for %r in %r (> %.1f km)",
        name,
        destination,
        radius,
    )
    return None
