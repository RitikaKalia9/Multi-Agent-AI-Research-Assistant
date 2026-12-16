"""Tunable settings, all overridable through environment variables (.env)."""

import os

from dotenv import load_dotenv

load_dotenv()


def _num(name, default, cast=int):
    try:
        return cast(os.getenv(name, "").strip() or default)
    except ValueError:
        print(f"[CONFIG] Ignoring invalid {name}; using {default}")
        return default


# Retrieval
DEFAULT_PAPER_LIMIT = _num("DEFAULT_PAPER_LIMIT", 40)
MAX_PAPER_LIMIT = _num("MAX_PAPER_LIMIT", 40)
MIN_PAPER_LIMIT = 4
METADATA_LOOKUP = _num("METADATA_LOOKUP", 1) == 1  # Crossref lookups for web results

# Lexical relevance (TF-IDF cosine similarity between the topic and title + abstract).
# With semantic scoring on, a paper is dropped/flagged only if BOTH signals are weak.
MIN_RELEVANCE = _num("MIN_RELEVANCE", 0.02, float)  # below this the lexical signal is "unrelated"
LOW_RELEVANCE = _num("LOW_RELEVANCE", 0.07, float)  # below this the lexical signal is "weak"
MIN_RELEVANT_PAPERS = 3

# Hybrid ranking (lexical TF-IDF + semantic Sentence-Transformer embeddings)
QUERY_EXPANSION = _num("QUERY_EXPANSION", 1) == 1  # LLM expands the topic before searching
MAX_EXPANSION_TERMS = _num("MAX_EXPANSION_TERMS", 12)  # related terms used for scoring
MAX_EXPANSION_QUERIES = _num("MAX_EXPANSION_QUERIES", 3)  # extra searches per source
CANDIDATE_POOL_FACTOR = _num("CANDIDATE_POOL_FACTOR", 2)  # fetch N x the limit, keep the best
SEMANTIC_ENABLED = _num("SEMANTIC_ENABLED", 1) == 1  # 0 = TF-IDF only, no model download
EMBEDDING_MODEL = (os.getenv("EMBEDDING_MODEL") or "sentence-transformers/all-MiniLM-L6-v2").strip()
RANKING_METHOD = (os.getenv("RANKING_METHOD") or "weighted").strip().lower()  # weighted | rrf
LEXICAL_WEIGHT = min(1.0, max(0.0, _num("LEXICAL_WEIGHT", 0.4, float)))  # semantic = 1 - this
LEXICAL_SATURATION = _num("LEXICAL_SATURATION", 0.25, float)  # TF-IDF cosine that counts as 1.0
RRF_K = _num("RRF_K", 60)  # reciprocal-rank-fusion constant
EXPANSION_ORIGINAL_WEIGHT = _num("EXPANSION_ORIGINAL_WEIGHT", 0.6, float)  # topic vs expansion
MIN_SEMANTIC = _num("MIN_SEMANTIC", 0.20, float)  # dropped only if lexical AND semantic are below
LOW_SEMANTIC = _num("LOW_SEMANTIC", 0.35, float)  # flagged if semantic is below this (and lexical is weak, unless topic parts are used)
LOW_FACET_SEMANTIC = _num("LOW_FACET_SEMANTIC", 0.20, float)  # with topic parts: weakest part below this = flagged
DUPLICATE_SIMILARITY = _num("DUPLICATE_SIMILARITY", 0.98, float)  # abstract-embedding duplicates
if RANKING_METHOD not in ("weighted", "rrf"):
    print(f"[CONFIG] Ignoring invalid RANKING_METHOD {RANKING_METHOD!r}; using 'weighted'")
    RANKING_METHOD = "weighted"

# Cluster quality. Silhouette runs from -1 to 1; text rarely exceeds 0.3. Below MIN_SILHOUETTE the
# groups are not separated well enough to be reported as research themes.
MIN_SILHOUETTE = _num("MIN_SILHOUETTE", 0.10, float)
CLUSTER_NULL_RUNS = _num("CLUSTER_NULL_RUNS", 20)  # shuffled-data runs a silhouette must beat (0 = off)
CLUSTER_ON_EMBEDDINGS = _num("CLUSTER_ON_EMBEDDINGS", 1) == 1  # dense embeddings cluster text better than TF-IDF

# Relevance gate. Papers that fail it are removed from the analysis (and listed in the report),
# not just flagged, as long as enough relevant papers remain.
EXCLUDE_LOW_RELEVANCE = _num("EXCLUDE_LOW_RELEVANCE", 1) == 1
EXCLUDE_MAX_SHARE = _num("EXCLUDE_MAX_SHARE", 0.25, float)  # never exclude more than this share of the candidates
FACET_TERM_WEIGHT = _num("FACET_TERM_WEIGHT", 0.5, float)  # weight of a topic part's related terms (0 = phrase only)
DERIVE_FACETS = _num("DERIVE_FACETS", 1) == 1  # split "X in Y" topics into parts when the LLM gives none
FACET_RELATIVE = _num("FACET_RELATIVE", 0.5, float)  # weakest topic part must reach this share of the pool median

# LLM budget. Defaults are sized for Groq's free plan (8,000 tokens per minute).
PROMPT_PAPER_CHARS = _num("PROMPT_PAPER_CHARS", 8000)  # all abstracts in one prompt
LLM_TPM_LIMIT = _num("LLM_TPM_LIMIT", 8000)  # raise this on a paid plan
STAGE_DELAY_SECONDS = _num("STAGE_DELAY_SECONDS", 45.0, float)  # pause between agents
LLM_RETRIES = _num("LLM_RETRIES", 4)
JOB_TIMEOUT_SECONDS = _num("JOB_TIMEOUT_SECONDS", 900)


def clamp_limit(value) -> int:
    value = DEFAULT_PAPER_LIMIT if value is None else int(value)
    return max(MIN_PAPER_LIMIT, min(MAX_PAPER_LIMIT, value))
