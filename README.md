# Multi-Agent AI Research Assistant

Four CrewAI agents (ML Research Discovery, Literature Analyst, Fact Checker,
Report Writer) collaborate sequentially through Groq to produce a research
report.

## Setup (Windows PowerShell)

    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt

Copy `.env.example` to `.env` and add your Groq API key.

## Run

    python main.py

Reports are saved as Markdown in the `outputs/` folder.

## Workflow

Topic -> ML Research Discovery -> Literature Analyst -> Fact Checker -> Report Writer -> Report

Every run searches arXiv and the web (Tavily, needs `TAVILY_API_KEY`) for fresh
papers. The LLM first expands the topic into related technical terms; both
sources are searched with the original topic and the expanded queries. A hybrid
of TF-IDF and Sentence-Transformer similarity ranks the papers and K-Means
clusters them in memory before the ML Research Discovery agent writes the
overview. Papers are not stored on disk; only the final report is saved.

## Features

- **Topic check:** tolerates spelling mistakes; rejects empty, numeric and random input. The LLM judges meaning.
- **Topic expansion:** the LLM suggests related concepts, synonyms, keywords and extra search queries. They are search aids only, never evidence. If the LLM call fails, the run continues with the topic alone.
- **Topic parts:** for a topic that combines subjects (e.g. "transformer self-attention" + "healthcare") the LLM lists the parts. Each paper is scored against every part and its semantic score is the weakest of them, so a paper about only one part is flagged as low relevance and ranked last. Single-subject topics are scored as a whole.
- **Web clean-up:** page furniture in Tavily excerpts ("Open access", "Cite this article", "Download PDF", access and citation counts ...) is removed before ranking and clustering.
- **Retrieval:** arXiv and Tavily are searched with the topic and the expanded queries. A pool of 2 x the limit is fetched, ranked, and the best papers kept (40 by default, the maximum; configurable in the UI and `.env`). Duplicates are removed by DOI, arXiv ID, URL, title, near-identical title and near-identical abstract embedding. Web metadata comes from Crossref.
- **Ranking (hybrid):** lexical score = TF-IDF cosine (best of the topic alone and topic + expansion); semantic score = Sentence-Transformer embedding cosine (topic blended with the expansion terms). They are fused by a weighted sum (default) or reciprocal-rank fusion. A paper is dropped or flagged as low relevance only when BOTH scores are weak, so papers that use different wording are kept. If the embedding model cannot load, ranking falls back to TF-IDF only and says so in the report. K-Means themes are built from the relevant papers.
- **Fact checking:** claims need an exact quote and matching figures from a retrieved abstract, checked in code.

## Reliability checks

- **Clusters are only reported as themes when they are real.** K-Means runs on the sentence embeddings (TF-IDF if the model is unavailable), with k capped so groups average at least 4 papers. The silhouette score must reach `MIN_SILHOUETTE` (0.10) *and* beat the 95th percentile of the same clustering run on column-shuffled data (`CLUSTER_NULL_RUNS`, 20), because silhouette is inflated for few points in many dimensions. Otherwise the papers are shown as one broad theme and the agents and the report are told not to present any grouping as a finding.
- **Fact checking understands bounds and rounding.** "More than 87%" is backed by 87.6%, and "87%" or "88%" is accepted as 87.6% rounded or cut to fewer decimals. Wrong figures, wrong units and claims more precise than the source are still flagged. Calendar years are not treated as findings: they are compared with the papers' publication years (one cited paper: that paper's year; several: any retrieved paper's year). "3-D", "3D" and "5-fold" are not figures. If the agent's quote is slightly off, the real abstract sentence is located and shown; an invented quote can never verify a claim.
- **Metadata is recovered, validated and never guessed.** A generic page title such as "Frontiers" is replaced by the title of the DOI taken from the page URL (Crossref); PubMed and PMC pages are resolved through Europe PMC; as a last resort the page's own `citation_*` meta tags are read (only if its title matches); title searches are narrowed by the publisher's DOI prefix. `metadata.validate` fills an arXiv year from the arXiv ID, drops web results whose title is still a site name, and records missing or inconsistent fields, which the report lists under "Metadata check".
- **Off-topic papers leave the analysis.** The topic is split into its parts ("generative ai", "healthcare"), by the LLM or, if it gives none, by `derive_facets`. Each part is widened with the LLM's related terms that belong to it (so "health care" also covers imaging, EHR and clinical terms, not just papers that say "care"). A paper whose weakest part scores below `LOW_FACET_SEMANTIC` or below `FACET_RELATIVE` x the pool median is excluded (not just flagged), at most `EXCLUDE_MAX_SHARE` of the candidates, worst first, and the report names them. Set `EXCLUDE_LOW_RELEVANCE=0` to flag only.

| Variable | Default | Meaning |
|---|---|---|
| `MIN_SILHOUETTE` | 0.10 | minimum silhouette for clusters to count as themes |
| `CLUSTER_NULL_RUNS` | 20 | shuffled-data runs the silhouette must beat (0 = off) |
| `CLUSTER_ON_EMBEDDINGS` | 1 | cluster on embeddings instead of TF-IDF |
| `EXCLUDE_LOW_RELEVANCE` | 1 | remove weakly related papers from the analysis |
| `FACET_RELATIVE` | 0.6 | weakest topic-part score must reach this share of the pool median |
| `EXCLUDE_MAX_SHARE` | 0.25 | never exclude more than this share of the candidate papers (worst first) |
| `FACET_TERM_WEIGHT` | 0.5 | how much a topic part's related terms widen it (0 = bare phrase only) |
| `DERIVE_FACETS` | 1 | split "X in Y" topics into parts when the LLM gives none |

## Hybrid ranking settings (all optional, in `.env`)

| Variable | Default | Meaning |
|---|---|---|
| `QUERY_EXPANSION` | 1 | 0 = search with the topic only |
| `MAX_EXPANSION_TERMS` / `MAX_EXPANSION_QUERIES` | 12 / 3 | size of the expansion |
| `CANDIDATE_POOL_FACTOR` | 2 | fetch this many times the paper limit, keep the best |
| `SEMANTIC_ENABLED` | 1 | 0 = TF-IDF only, nothing is downloaded |
| `EMBEDDING_MODEL` | sentence-transformers/all-MiniLM-L6-v2 | any Sentence-Transformers model name or local folder |
| `RANKING_METHOD` | weighted | `weighted` or `rrf` |
| `LEXICAL_WEIGHT` | 0.4 | weight of TF-IDF in the fusion (semantic = 1 - this) |
| `LEXICAL_SATURATION` | 0.25 | TF-IDF cosine that counts as a full lexical match in the weighted sum |
| `MIN_RELEVANCE` / `MIN_SEMANTIC` | 0.02 / 0.20 | a paper is dropped only if it is below BOTH |
| `LOW_RELEVANCE` / `LOW_SEMANTIC` | 0.07 / 0.35 | flagged if below BOTH (topic scored as a whole) |
| `LOW_FACET_SEMANTIC` | 0.15 | with topic parts: flagged if the weakest part scores below this |
| `DUPLICATE_SIMILARITY` | 0.98 | abstract-embedding cosine above which two papers count as the same |

The first run downloads the embedding model (about 90 MB) and needs
`pip install -r requirements.txt` (sentence-transformers pulls in PyTorch). The score
thresholds are starting values: run `python live_hybrid_check.py` and adjust them to
your model and topics.

## Live check of the retrieval

    python live_hybrid_check.py
    python live_hybrid_check.py "Transformers" --limit 20

Needs internet and `GROQ_API_KEY` (and `TAVILY_API_KEY` for web results). It prints the
expansion, the candidate pool and, for each paper, the hybrid, lexical and semantic
scores plus whether the old TF-IDF-only rule would have dropped it.

## Limits

- Only abstracts or search excerpts are checked, never full texts.
- A "Verified" quote is matched in code, but whether it fully implies the claim is still the LLM's judgement.
- Numbers written as words ("twenty-four") are not checked.
- On Groq's free plan a run is paced over several minutes, and the daily token cap allows only a few runs.

## Tests

    pip install pytest httpx
    python -m pytest -q tests

Terminal 1: backend

powershell
$env:PYTHONUTF8 = "1"
uvicorn api:app --host 127.0.0.1 --port 8000

Don’t add --reload. It would restart the server and kill a running research job.

Terminal 2: frontend (open a new terminal, no venv needed)

powershell
cd frontend
python -m http.server 5500