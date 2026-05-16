## OpenRouter, pgvector, and Redis

The backend supports Gemini, local GGUF, and OpenRouter chat providers. Set these variables in `.env` to enable OpenRouter:

```env
OPENROUTER_API_KEY=your_key_here
OPENROUTER_MODEL=openai/gpt-4o-mini
OPENROUTER_EMBEDDING_MODEL=openai/text-embedding-3-small
OPENROUTER_EMBEDDING_DIMENSIONS=1536
```

Semantic search uses pgvector on the existing PostgreSQL database. Install/enable the `vector` extension in that database, then start the app; startup runs the vector schema automatically. If pgvector is unavailable, the app still runs with exact Q/A lookup and normal document context.

Redis caching is optional but enabled when `REDIS_URL` is set:

```env
REDIS_URL=redis://localhost:6379/0
ANSWER_CACHE_TTL_SECONDS=86400
EMBEDDING_CACHE_TTL_SECONDS=604800
```

After changing dependencies, install them with:

```bash
pip install -r requirements.txt
```
