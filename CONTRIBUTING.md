# Contributing to TravelAI

Contributions are welcome. Keep pull requests focused, tested, and honest about measured performance.

## Local Setup

1. Clone the repository and install dependencies with `uv`:
   ```bash
   git clone https://github.com/Shaurya-Sanchay/Travel-Ai.git
   cd Travel-Ai
   uv sync
   ```
2. Copy `.env.example` to `.env` and fill in your API keys (`GROQ_API_KEY`, `DATABASE_URL`, `TAVILY_API_KEY`, `AVIATIONSTACK_API_KEY`, `OPENWEATHER_API_KEY`). Never commit `.env`.
3. Optionally build the Wikivoyage index locally:
   ```bash
   uv run python -m src.rag.build_kb
   ```
4. Start the server:
   ```bash
   uv run python app.py
   ```
   API documentation is available at `http://127.0.0.1:8000/docs`.

## Checks Before Submitting a PR

Run all checks locally before opening a pull request:

```bash
uv run --with pytest pytest -v tests/
uv run --with ruff ruff check --select E,F,W --ignore E402,E501 app.py src/ tests/
bash scripts/build-frontend.sh
```

## Guidelines

- Keep external network, LLM, and database calls mocked in unit tests under `tests/`.
- Preserve GPL-3.0 licensing and CC BY-SA 4.0 attribution (`kb/ATTRIBUTION.md`, OpenStreetMap footer).
- Only document metrics and latency numbers that were directly observed in a test or benchmark run.
