# E-Commerce Product Search Chatbot

A conversational product-search assistant that lets users query a product catalog
in natural language — e.g. *"Samsung phones under 20000"* or *"waterproof
headphones"* — instead of using manual filters. Built with a FastAPI backend
and a Streamlit chat frontend.

## Demo

https://www.loom.com/share/ae8f08895b5e49df925de63599f0f0e3

## What it does

The user types a query in the Streamlit chat UI. That query is sent to a
FastAPI `/chat` endpoint, which runs it through a layered pipeline:

1. **Exact product match** — checks if a known product name appears verbatim
   in the query.
2. **Rule-based parsing** — regex extracts category, brand, and price
   constraints (`above`, `under`, `between`, etc.).
3. **Strict filtering** — if a category was parsed, results are filtered
   exactly on category/brand/price, no semantic fuzziness.
4. **Intent classification** — if no direct filter match, the query's intent
   (e.g. "wants a laptop") is classified via embedding similarity against a
   fixed intent set, and used to pick a category.
5. **Semantic search (fallback)** — if nothing else matched, the query is
   embedded and compared against all product embeddings via cosine
   similarity, returning the closest products.

Each stage only runs if the previous one produced nothing, so exact/precise
matches always win over fuzzy semantic guesses.

## Why these choices

- **Layered pipeline over pure semantic search.** Pure embedding similarity
  alone frequently returned near-miss products — right category, wrong brand,
  or vice versa. Doing strict rule-based filtering first and falling back to
  semantic search only when rules find nothing gave much more precise,
  predictable results for a shopping use case where exact category/brand/price
  matches matter more than "close enough."
- **`sentence-transformers` (all-MiniLM-L6-v2)** for embeddings — small
  (~90MB), fast on CPU, and accurate enough for short product/intent queries
  without needing a GPU.
- **PyTorch as the backend** for `sentence-transformers` — the standard,
  best-supported backend for this library, with no extra setup required
  beyond `pip install`.
- **FastAPI + Streamlit split** — keeps the "brain" (matching/search logic) as
  a stateless API, separate from the UI, so the backend could be reused by a
  different frontend (mobile app, website widget) without changes.

## Setup

```bash
pip install -r requirements.txt

# Terminal 1: start the backend (run from the project root)
python -m uvicorn app.main:app --reload

# Terminal 2: start the frontend (run from the project root)
streamlit run frontend/streamlit_app.py
```

The Streamlit app talks to the backend at `http://127.0.0.1:8000/chat`. Both
must be running simultaneously, in separate terminals.

The app downloads `all-MiniLM-L6-v2` via `sentence-transformers` on first run
(requires internet, ~90MB); it's cached locally after that.

## Known limitations

- **Regex-based parsing is brittle.** Compound queries ("Samsung or Apple
  phones"), negations ("not Xiaomi"), or unusual price phrasing aren't
  handled — the parser only recognizes a fixed set of patterns.
- **Static catalog.** Products are loaded from a precomputed `.pkl` file, not
  a live database, so the catalog doesn't reflect real-time stock or pricing.
- **No conversation memory.** Each query is handled independently; the bot
  can't handle follow-ups like "what about in blue?" that depend on the
  previous turn.
- **Intent classification accuracy drops on short/ambiguous queries** (e.g.
  a single word), since there's less semantic signal to embed.
- **First-run latency.** The initial model download and load can take a
  noticeable moment before the backend is ready to serve requests.

## What I'd improve with more time

- Replace regex parsing with a lightweight NER model for more robust entity
  extraction (multi-brand queries, negations, relative prices).
- Add session-based conversation memory so users can refine results across
  turns.
- Connect to a live product database/API instead of a static pickle file.
- Add evaluation metrics (precision/recall on a labeled query set) to
  quantify search quality instead of relying on manual spot-checks.
- Bundle/cache the model locally so first-run doesn't require a live
  download.

## Tradeoffs considered

| Decision | Alternative considered | Why this choice |
|---|---|---|
| Layered rules → semantic fallback | Pure semantic search | Precision on category/brand/price matters more than recall for shopping queries |
| all-MiniLM-L6-v2 | Larger sentence-transformer models | Fast enough for real-time chat on CPU; catalog and intents are short text, don't need a bigger model |
| FastAPI + Streamlit (two processes) | Single Streamlit app with inline logic | Keeps matching logic reusable behind an API, independent of the UI |

## Project structure

```
ecom_chatbot/
├── app/
│   ├── main.py          # FastAPI endpoint + response formatting
│   └── utils.py         # Intent detection, parsing, filtering, semantic search
├── frontend/
│   └── streamlit_app.py # Chat UI
├── models/
│   └── ecommerce_chatbot.pkl  # Precomputed product/intent embeddings
└── requirements.txt
```