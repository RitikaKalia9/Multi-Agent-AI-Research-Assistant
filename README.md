# Multi-Agent AI Research Assistant

A multi-agent AI research assistant built using **CrewAI, FastAPI, Groq, Python, and JavaScript**.

Four AI agents collaborate sequentially to automate the research process, from topic exploration and scientific paper retrieval to literature analysis, claim verification, and final report generation.

## Overview

The system accepts a research topic and produces a structured Markdown research report using four specialized AI agents.

It retrieves research papers from arXiv and the web, ranks them using hybrid retrieval (TF-IDF + Sentence Transformer embeddings), identifies research themes using K-Means clustering, and generates a report with citations.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| CrewAI | Multi-agent orchestration |
| FastAPI | Backend API |
| Uvicorn | ASGI server |
| Groq | LLM inference |
| Tavily | Web search and research retrieval |
| arXiv API | Scientific paper retrieval |
| TF-IDF | Lexical similarity |
| FastEmbed | Semantic embeddings |
| K-Means | Research paper clustering |
| Crossref | Research paper metadata |
| HTML, CSS, JavaScript | Frontend |

## Multi-Agent Architecture

The system consists of four specialized agents that execute sequentially.

| Agent | Key | Responsibility |
|---|---|---|
| Research Agent | `ml_discovery` | Searches arXiv and the web, ranks and clusters papers, and prepares the research overview. |
| Analysis Agent | `literature_analyst` | Compares papers, extracts common findings and trends, and identifies research gaps. |
| Decision Agent | `fact_checker` | Verifies claims, quotations, figures, and supporting evidence against retrieved abstracts. |
| Writing Agent | `report_writer` | Combines the outputs into a structured Markdown report with citations. |

## System Workflow

```text
             Research Topic
                   |
                   v
             FastAPI Backend
                   |
                   v
        +----------------------+
        |   Research Agent     |
        |                      |
        | Topic Expansion      |
        | arXiv + Tavily Search|
        | Hybrid Ranking       |
        | K-Means Clustering   |
        +----------------------+
                   |
                   v
        +----------------------+
        |   Analysis Agent     |
        |                      |
        | Literature Analysis  |
        | Trends and Research  |
        | Gaps                 |
        +----------------------+
                   |
                   v
        +----------------------+
        |   Decision Agent     |
        |                      |
        | Claim Verification   |
        | Quote and Figure     |
        | Validation           |
        +----------------------+
                   |
                   v
        +----------------------+
        |    Writing Agent     |
        |                      |
        | Structured Report    |
        | Citations             |
        +----------------------+
                   |
                   v
           Final Research Report
                   |
                   v
              outputs/
```

## Key Features

### 1. Intelligent Topic Processing
- Validates research topics and tolerates spelling mistakes.
- Expands topics into related technical concepts, synonyms, and search queries using an LLM.
- Splits multi-part topics into individual facets for better relevance evaluation.
- Continues with the original topic if LLM-based expansion fails.

### 2. Research Paper Retrieval
- Retrieves papers from arXiv and web sources through Tavily.
- Searches using both the original topic and expanded queries.
- Retrieves a larger candidate pool before selecting the most relevant papers.
- Removes duplicates using DOI, arXiv ID, URL, title, and abstract similarity.
- Recovers and validates publication metadata using Crossref and other metadata sources.

### 3. Hybrid Paper Ranking

Combines lexical and semantic similarity to improve paper retrieval.

**TF-IDF (Lexical Similarity):**
- Measures keyword overlap between the research topic and paper content.
- Identifies papers containing relevant technical terminology.

**Sentence Embeddings (Semantic Similarity):**
- Uses FastEmbed with `sentence-transformers/all-MiniLM-L6-v2`.
- Converts text into numerical vector representations.
- Captures contextual similarity even when different words express similar concepts.

**Hybrid Ranking:**
- Combines lexical and semantic scores using weighted fusion or Reciprocal Rank Fusion (RRF).
- Retains relevant papers that may use different terminology.
- Flags or excludes weakly related papers based on configurable thresholds.

### 4. Research Clustering
- Applies K-Means clustering to group related research papers.
- Uses sentence embeddings or TF-IDF features for clustering.
- Evaluates cluster quality using silhouette scores.
- Compares observed clustering against shuffled-data baselines.
- Reports themes only when the reliability conditions are satisfied.

### 5. Claim Verification
- Checks claims against retrieved research abstracts.
- Validates exact quotations and numerical findings.
- Handles rounding, numerical bounds, units, and publication years.
- Flags unsupported, inconsistent, or overly precise claims.
- Prevents invented quotations from being marked as verified.

### 6. Automated Report Generation
- Combines the outputs of all four agents.
- Produces a structured Markdown research report.
- Includes citations, findings, research gaps, and metadata checks.
- Saves the final report in the `outputs/` directory.

## Project Structure

```text
Multi-Agent-AI-Research-Assistant/
│
├── agents/                 # Four specialized CrewAI agent definitions
├── config/                 # Application configuration
│
├── frontend/
│   ├── css/                # Frontend styling
│   ├── js/
│   │   ├── api.js          # Backend API communication
│   │   ├── app.js          # Frontend application logic
│   │   ├── config.js       # API URL, polling and agent configuration
│   │   ├── icons.js        # Icon management
│   │   └── markdown.js     # Markdown rendering
│   │
│   ├── app.js              # Additional frontend script
│   └── index.html          # Main frontend entry point
│
├── outputs/                # Generated research reports
├── services/               # Research, retrieval and supporting services
├── tasks/                  # Agent task definitions
├── tests/                  # Automated tests
├── venv/                   # Python virtual environment (local only)
│
├── .env                    # API keys and environment variables
├── .env.example            # Environment variable template
├── .gitignore
│
├── api.py                  # FastAPI application and API endpoints
├── main.py                 # Command-line research workflow
├── live_hybrid_check.py    # Live hybrid retrieval evaluation
├── requirements.txt        # Python dependencies
│
├── test_arxiv.py           # arXiv retrieval test
├── test_groq.py            # Groq connectivity test
└── test_researcher.py      # Researcher functionality test
```

## Installation and Setup

### Prerequisites

- Python 3.10 or compatible version supported by the dependencies.
- Git.
- Groq API key.
- Tavily API key (for web research).
- Internet connection.

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd Multi-Agent-AI-Research-Assistant
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and add the required API keys.

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Use the variable names specified in `.env.example` and configure any additional settings required by your implementation.

## Running Locally

The application has two components: a FastAPI backend and a static frontend.

### Terminal 1: Start the Backend

Run from the project root:

```powershell
.\venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

The backend will be available at:

- API: http://127.0.0.1:8000
- API Documentation: http://127.0.0.1:8000/docs
- Health Check: http://127.0.0.1:8000/api/health

### Terminal 2: Start the Frontend

Open a second terminal:

```powershell
cd frontend
python -m http.server 5500
```

Open the application:

http://127.0.0.1:5500

### Local and Production Backend Configuration

The frontend supports automatic backend selection through `frontend/js/config.js`.

- Localhost automatically connects to `http://127.0.0.1:8000`.
- The deployed frontend connects to the configured Render backend URL.
- `window.BACKEND_URL` can override the default backend URL.

This allows the same frontend codebase to run locally and in production without manually switching URLs.

## Deployment on Render

The backend can be deployed as a Render Web Service.

**Build Command:**

```bash
pip install -r requirements.txt
```

**Start Command:**

```bash
uvicorn api:app --host 0.0.0.0 --port $PORT
```

Configure the required API keys and environment variables in the Render dashboard.

The frontend must use the deployed backend URL, and the backend must allow the frontend origin through CORS configuration.

## Running the Research Workflow from the Command Line

The research workflow can also be executed independently of the web interface:

```bash
python main.py
```

Generated Markdown reports are saved in `outputs/`.

## Live Hybrid Retrieval Evaluation

The retrieval pipeline can be tested independently:

```bash
python live_hybrid_check.py
```

For a specific research topic:

```bash
python live_hybrid_check.py "Transformers" --limit 20
```

The script displays:
- Expanded research queries.
- Retrieved candidate papers.
- Hybrid ranking scores.
- Lexical similarity scores.
- Semantic similarity scores.
- Comparison with the previous TF-IDF-only filtering rule.

Requires internet access and the relevant API keys.

## Configuration

The retrieval and clustering pipeline supports configurable parameters through `.env`.

### Clustering and Relevance Settings

| Variable | Default | Description |
|---|---:|---|
| `MIN_SILHOUETTE` | `0.10` | Minimum silhouette score for accepting clusters as themes. |
| `CLUSTER_NULL_RUNS` | `20` | Number of shuffled-data comparisons. |
| `CLUSTER_ON_EMBEDDINGS` | `1` | Use embeddings instead of TF-IDF for clustering. |
| `EXCLUDE_LOW_RELEVANCE` | `1` | Exclude weakly related papers. |
| `FACET_RELATIVE` | `0.6` | Relative relevance threshold for topic facets. |
| `EXCLUDE_MAX_SHARE` | `0.25` | Maximum proportion of candidates that can be excluded. |
| `FACET_TERM_WEIGHT` | `0.5` | Weight assigned to related terms when widening topic facets. |
| `DERIVE_FACETS` | `1` | Automatically derive topic facets when needed. |

### Hybrid Ranking Settings

| Variable | Default | Description |
|---|---|---|
| `QUERY_EXPANSION` | `1` | Enable or disable LLM-based query expansion. |
| `MAX_EXPANSION_TERMS` | `12` | Maximum expansion terms. |
| `MAX_EXPANSION_QUERIES` | `3` | Maximum additional search queries. |
| `CANDIDATE_POOL_FACTOR` | `2` | Candidate pool multiplier. |
| `SEMANTIC_ENABLED` | `1` | Enable or disable semantic ranking. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model used by FastEmbed. |
| `RANKING_METHOD` | `weighted` | Ranking fusion method: `weighted` or `rrf`. |
| `LEXICAL_WEIGHT` | `0.4` | Weight assigned to lexical similarity. |
| `LEXICAL_SATURATION` | `0.25` | Lexical score saturation threshold. |
| `MIN_RELEVANCE` | `0.02` | Minimum lexical relevance threshold. |
| `MIN_SEMANTIC` | `0.20` | Minimum semantic relevance threshold. |
| `LOW_RELEVANCE` | `0.07` | Lexical threshold for flagging low relevance. |
| `LOW_SEMANTIC` | `0.35` | Semantic threshold for flagging low relevance. |
| `LOW_FACET_SEMANTIC` | `0.15` | Minimum semantic score for the weakest topic facet. |
| `DUPLICATE_SIMILARITY` | `0.98` | Abstract similarity threshold for duplicate detection. |

## Testing

Run the automated test suite:

```bash
python -m pip install pytest httpx
python -m pytest -q tests
```

Individual tests:

```bash
python test_arxiv.py
python test_groq.py
python test_researcher.py
```

## Reliability and Limitations

- Research retrieval uses abstracts and web search excerpts, not complete paper texts.
- Fact verification checks quotations and figures against retrieved abstracts, but semantic entailment still involves LLM judgement.
- Numerical values written as words are not checked by the numerical validation logic.
- Metadata recovery depends on external services and their availability.
- Semantic ranking falls back to TF-IDF if the embedding model cannot load.
- Clustering is reported as a research theme only when its reliability checks pass.
- Groq free-tier rate limits and token quotas can affect execution time and the number of research runs.

## Important Notes

- The first semantic retrieval run downloads the embedding model (approximately 90 MB).
- FastEmbed uses ONNX Runtime for embedding generation; PyTorch is not required for this embedding pipeline.
- Research papers are processed in memory and are not stored individually on disk.
- Only the final generated report is saved in `outputs/`.
- API keys must never be committed to GitHub.

## Future Improvements

- Improve memory efficiency for resource-constrained deployments.
- Add support for full-text research paper analysis.
- Improve asynchronous task management and recovery.
- Add more research evaluation metrics.
- Expand support for additional scholarly databases.

## License

Add the appropriate license information for this repository.

---

**Multi-Agent AI Research Assistant**  
Automating literature discovery, analysis, verification, and research report generation using collaborative AI agents.
