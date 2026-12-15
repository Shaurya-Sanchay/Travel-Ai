"""Build a lightweight ONNX + NumPy travel knowledge base from Wikivoyage."""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import requests

from src.config.settings import GEOCODE_USER_AGENT, RAG_EMBED_MODEL, RAG_INDEX_DIR

logger = logging.getLogger(__name__)

WIKIVOYAGE_API_URL = "https://en.wikivoyage.org/w/api.php"

DEFAULT_DESTINATIONS = [
    "Paris",
    "Tokyo",
    "Kyoto",
    "Bali",
    "Bangkok",
    "Singapore",
    "London",
    "Amsterdam",
    "Berlin",
    "Prague",
    "Rome",
    "Barcelona",
    "Lisbon",
    "Istanbul",
    "Dubai",
    "New York City",
    "San Francisco",
    "Sydney",
    "Seoul",
    "Marrakech",
    "Cairo",
    "Cape Town",
    "Rio de Janeiro",
    "Mexico City",
    "Reykjavik",
    "Vienna",
    "Zurich",
    "Hanoi",
    "Chiang Mai",
    "Kathmandu",
]

_HEADING_RE = re.compile(r"^(={2,4})\s*(.+?)\s*\1\s*$")

_SKIP_SECTIONS = {
    "go next",
    "connect",
    "cope",
    "work",
    "study",
    "learn",
    "other destinations",
}

_CATEGORY_BY_SECTION = {
    "see": "sights",
    "do": "activities",
    "eat": "food",
    "drink": "food",
    "sleep": "hotels",
    "get in": "transit",
    "get around": "transit",
    "buy": "shopping",
    "stay safe": "safety",
    "stay healthy": "safety",
    "understand": "overview",
}


def fetch_wikivoyage_article(city: str, timeout: int = 15) -> tuple[str, str]:
    """Fetch plain-text extract and canonical URL for a Wikivoyage page."""

    response = requests.get(
        WIKIVOYAGE_API_URL,
        params={
            "action": "query",
            "prop": "extracts|info",
            "explaintext": "1",
            "redirects": "1",
            "inprop": "url",
            "titles": city,
            "format": "json",
            "formatversion": "2",
        },
        headers={"User-Agent": GEOCODE_USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    pages = (payload.get("query") or {}).get("pages") or []
    if not pages or pages[0].get("missing"):
        raise ValueError(f"Wikivoyage page not found for {city!r}")

    page = pages[0]
    text = (page.get("extract") or "").strip()
    url = page.get("fullurl") or f"https://en.wikivoyage.org/wiki/{city.replace(' ', '_')}"
    return text, url


def _split_long_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Pack paragraphs up to max_chars; window overly long paragraphs."""

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            step = max(100, max_chars - overlap)
            for start in range(0, len(para), step):
                piece = para[start : start + max_chars].strip()
                if piece:
                    chunks.append(piece)
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    return chunks


def _section_category(top_section: str) -> str:
    return _CATEGORY_BY_SECTION.get(top_section.strip().lower(), "overview")


def chunk_wikivoyage_text(
    city: str,
    text: str,
    url: str,
    max_chars: int = 1000,
    overlap: int = 120,
) -> list[dict]:
    """Split a Wikivoyage plain-text article into section-tagged chunks."""

    if not text or not text.strip():
        return []

    sections: list[tuple[str, str, list[str]]] = []
    top_section = "Overview"
    sub_section = ""
    buffer: list[str] = []

    for line in text.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            if buffer:
                sections.append((top_section, sub_section, buffer))
                buffer = []
            level = len(match.group(1))
            title = match.group(2).strip()
            if level == 2:
                top_section = title
                sub_section = ""
            else:
                sub_section = title
        else:
            buffer.append(line)

    if buffer:
        sections.append((top_section, sub_section, buffer))

    chunks: list[dict] = []
    for top_sec, sub_sec, lines in sections:
        if top_sec.strip().lower() in _SKIP_SECTIONS:
            continue

        body = "\n".join(lines).strip()
        if len(body) < 40:
            continue

        section_label = f"{top_sec} > {sub_sec}" if sub_sec else top_sec
        category = _section_category(top_sec)

        for piece in _split_long_text(body, max_chars=max_chars, overlap=overlap):
            chunks.append(
                {
                    "city": city,
                    "section": section_label,
                    "category": category,
                    "text": piece,
                    "source": "wikivoyage",
                    "url": url,
                }
            )

    return chunks


def build_index(
    destinations: Optional[Iterable[str]] = None,
    output_dir: Optional[Path] = None,
    embed_model: str = RAG_EMBED_MODEL,
) -> dict:
    """Fetch Wikivoyage guides, chunk, embed with fastembed, and save index."""

    from fastembed import TextEmbedding

    target_dir = Path(output_dir or RAG_INDEX_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)

    cities = list(destinations or DEFAULT_DESTINATIONS)
    all_chunks: list[dict] = []
    indexed_cities: list[str] = []

    for city in cities:
        try:
            raw_text, url = fetch_wikivoyage_article(city)
            city_chunks = chunk_wikivoyage_text(city, raw_text, url)
            if city_chunks:
                all_chunks.extend(city_chunks)
                indexed_cities.append(city)
                logger.info("Indexed %s (%d chunks)", city, len(city_chunks))
        except Exception as error:
            logger.warning("Skipping %s: %s", city, error)

    if not all_chunks:
        raise RuntimeError("No chunks were produced from Wikivoyage.")

    for idx, chunk in enumerate(all_chunks):
        chunk["id"] = idx

    texts_to_embed = [
        f"{chunk['city']} — {chunk['section']}: {chunk['text']}"
        for chunk in all_chunks
    ]

    embedder = TextEmbedding(model_name=embed_model)
    batch_vectors = []
    total = len(texts_to_embed)
    for start in range(0, total, 256):
        batch = texts_to_embed[start : start + 256]
        batch_vecs = np.asarray(
            list(embedder.embed(batch, batch_size=32)),
            dtype=np.float32,
        )
        batch_vectors.append(batch_vecs)
        logger.info("Embedded %d / %d chunks", min(start + len(batch), total), total)

    vectors = np.vstack(batch_vectors)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    vectors = (vectors / norms).astype(np.float32)

    chunks_path = target_dir / "chunks.jsonl"
    embeddings_path = target_dir / "embeddings.npy"
    manifest_path = target_dir / "manifest.json"

    with chunks_path.open("w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    np.save(embeddings_path, vectors)

    manifest = {
        "embed_model": embed_model,
        "chunk_count": len(all_chunks),
        "embedding_dim": int(vectors.shape[1]),
        "destinations": indexed_cities,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "license": "CC BY-SA 4.0 (Wikivoyage contributors)",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Build the Wikivoyage travel knowledge base index."
    )
    parser.add_argument(
        "--destinations",
        nargs="*",
        default=None,
        help="Optional subset of Wikivoyage destination titles.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=RAG_INDEX_DIR,
        help="Output directory for chunks.jsonl, embeddings.npy, and manifest.json.",
    )
    parser.add_argument(
        "--model",
        default=RAG_EMBED_MODEL,
        help="FastEmbed embedding model name.",
    )
    args = parser.parse_args()

    manifest = build_index(
        destinations=args.destinations,
        output_dir=args.out,
        embed_model=args.model,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
