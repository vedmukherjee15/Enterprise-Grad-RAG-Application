import time
import logfire
from langchain_openai import OpenAIEmbeddings, embeddings
from app.config import settings


BATCH_SIZE = 50
_EMBEDDING_DIM = 1536
_FALLBACK_DIM_ = 768


_active_model : OpenAIEmbeddings | None = None
_model_type : str | None = None

def _probe_openai():
    try:
        embedding = OpenAIEmbeddings(
            model='text-embedding-3-small',
            openai_api_key=settings.OPENAI_API_KEY,
        )

        embedding.embed_query("test")
        logfire.info("✅ OpenAI Embeddings are available")
        return embedding
    
    except Exception as e:
        logfire.warning(f"❌ OpenAI Embeddings are not available: {e}")
        return None


def _load_fallback():
    from sentence_transformers import SentenceTransformer
    logfire.info("✅ Loading fallback embeddings model (sentence-transformers/all-mpnet-base-v2, 768-dim)")
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def _init():
    global _active_model, _model_type

    if _active_model is not None:
        return
    
    openai = _probe_openai()
    if openai:
        _active_model = openai
        _model_type = "openai"
    else:
        _active_model = _load_fallback()
        _model_type = "fallback"


def get_embedding_dim() -> int:
   
    _init()
    
    if _model_type == "openai":
        return _EMBEDDING_DIM
    else:
        return _FALLBACK_DIM_
    

def _embed_batch(batch: list[str]) -> list[list[float]]:
    if _model_type == "openai":
        # Exponential backoff: 1 s → 2 s → 4 s → 8 s (4 attempts total)
        for attempt in range(4):
            try:
                return _active_model.embed_documents(batch)
            except Exception as e:
                err = str(e).lower()
                is_rate_limit = any(x in err for x in ("429", "rate", "quota", "resource_exhausted"))
                if is_rate_limit and attempt < 3:
                    wait = 2 ** attempt
                    logfire.warning(
                        f"OpenAI rate limit hit — retrying in {wait}s "
                        f"(attempt {attempt + 1}/4)."
                    )
                    time.sleep(wait)
                else:
                    logfire.error(f"OpenAI embedding failed: {e}")
                    raise
        raise RuntimeError("OpenAI rate limit persisted after 4 attempts.")
    else:
        return _active_model.encode(batch, show_progress_bar=False).tolist()
    

def embed_query(query:str) -> list[float]:
    _init()
    if _model_type == "openai":
        return _active_model.embed_query(query)
    return _active_model.encode([query])[0].tolist()

def embed_texts(texts: list[str]) -> list[list[float]]:
    _init()
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        with logfire.span("Embed batch", model=_model_type, start=i, size=len(batch)):
            all_embeddings.extend(_embed_batch(batch))
    return all_embeddings


    

   