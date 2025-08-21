## Multilingual Knowledge Base (RAG)

A Retrieval-Augmented Generation (RAG) system that answers medical questions in English and Urdu using locally indexed PDF documents and a fallback web search, combined with an LLM for response generation. It includes a Flask API/UI, Pinecone vector search, sentence-transformers for multilingual embeddings, and an SQLite cache to reduce repeated LLM calls.

### Features
- Multilingual support: English and Urdu
- PDF ingestion with multiple chunking strategies: fixed, sentence, paragraph
- Vector search with Pinecone across multiple embedding models
- LLM response generation via Groq API
- Flask app with endpoints for querying, health check, cache viewing, and clearing
- SQLite-based response cache and JSON result logging

### Repository structure
```
rag_implementation/
  app.py                      # Flask server and routes
  rag_llm.py                  # RAG system orchestration and LLM calls
  query_embeddings.py         # Pinecone queries and model selection
  process_documents.py        # PDF ingestion and upsert to Pinecone
  cache_manager.py            # SQLite cache for responses
  templates/index.html        # Simple UI
  cache/response_cache.db     # Cache database (generated)
  results/                    # RAG result logs (generated)

scrapper/
  medlineplus_pdf_scraper.py  # Scraper for PDFs (optional)
  data/medlineplus/...        # English/Urdu PDFs
```

### Prerequisites
- Python 3.9+
- Pinecone account and indexes
- Groq API key

### Installation
```bash
python -m venv .venv
.venv\\Scripts\\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

pip install --upgrade pip
pip install flask python-dotenv sentence-transformers pinecone-client numpy PyPDF2 requests
# If needed for sentence-transformers:
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
```

### Environment variables
Create a `.env` file inside `rag_implementation/` (not at repo root):
```env
# LLM
GROQ_API_KEY=YOUR_GROQ_API_KEY

# Pinecone
PINECONE_API_KEY=YOUR_PINECONE_API_KEY
PINECONE_INDEX1=medical-qa-384d    # 384-dimension index name
PINECONE_INDEX2=medical-qa-768d    # 768-dimension index name
```

Notes:
- `rag_llm.py` loads `.env` from `rag_implementation/.env` specifically.
- `query_embeddings.py` expects two Pinecone indexes provided by env vars above.

### Data ingestion (PDFs -> Pinecone)
`process_documents.py` reads PDFs and upserts chunk embeddings to Pinecone using multiple models and chunk strategies.

Run with your data directory path (recommended):
```bash
python rag_implementation/process_documents.py "D:\\path\\to\\scrapper\\data\\medlineplus"
```

If no argument is provided, the script has a Windows-specific default path. Prefer passing your own path explicitly.

### Running the Flask app
```bash
python rag_implementation/app.py
# App runs on http://localhost:5000
```

### API endpoints
- POST `/query`
  - Body: `{ "query": "string", "language": "english" | "urdu" }`
  - Response: `{ success, response, cached, sources, source_type }`

- GET `/health`
  - Response: `{ status, rag_system, cache }`

- GET `/get-cached`
  - Returns all cached responses from SQLite

- POST `/clear-cache`
  - Clears the response cache

### How it works
1. Query comes in with a language tag.
2. `query_embeddings.py` queries Pinecone using multiple embedding models and aggregates top matches per chunking strategy.
3. `rag_llm.py` builds a language-appropriate prompt using the retrieved contexts.
4. Groq LLM generates the final answer. The answer and contexts are cached and logged.
5. If no local context is found, a lightweight web search is attempted and noted in the response.

### Caching and results
- Cache DB: `rag_implementation/cache/response_cache.db`
- Logged results: `rag_implementation/results/rag_results_*.json`

### Troubleshooting
- Empty results from Pinecone:
  - Ensure both indexes exist and match dimensions 384 and 768.
  - Confirm `.env` values for `PINECONE_INDEX1` and `PINECONE_INDEX2`.
  - Make sure ingestion ran successfully and documents were upserted.
- Unicode on Windows terminal:
  - `process_documents.py` sets code page 65001 automatically; use a UTF-8 compatible terminal.
- LLM errors:
  - Verify `GROQ_API_KEY` is valid and the model `llama-3.1-8b-instant` is accessible.

### Security
- Do not commit `.env`, cache DB, or generated results.
- Review result files before sharing; they may include excerpts of source content.


