<p align="center">
  <img src="agents-carousel.svg" alt="Animated carousel of the four agents: Find, Compare, Check, Write" width="100%">
</p>


# Multi-Agent AI Research Assistant

## 1. Prerequisites and Technology Stack

A multi-agent AI research assistant built using **CrewAI, FastAPI, Groq, Python, and JavaScript**.

### Technology Stack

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
| Gemini API / FastEmbed | Semantic embeddings |
| K-Means | Research paper clustering |
| Crossref | Research paper metadata |
| HTML, CSS, JavaScript | Frontend |

## 2. Overview

**Input:** The system accepts a research topic from the user.

**Output:** The system generates a structured Markdown research report with citations.

Four AI agents collaborate sequentially to automate the research process through the following stages:

- **Retrieval:** Topic exploration and scientific paper retrieval.
- **Analysis:** Literature analysis, comparison of papers, and identification of research gaps.
- **Verification:** Verification of claims, quotations, and numerical findings.
- **Final Report:** Generation of a structured research report.

## 3. Main Components – Four AI Agents

Each agent is responsible for a specialized task in the research pipeline.

### Agent 1: Research Agent – Retrieval

**Purpose:** Discover and retrieve relevant research papers based on the user's topic.

**Working:**

- Accepts the research topic as input.
- Cleans the topic by removing subtitles and framing words such as "The Role of".
- Uses Groq LLM to expand the topic into related technical concepts, keywords, synonyms, and additional search queries.
- Searches for research papers using the **arXiv API** and the **Tavily API**.
- Retrieves a larger pool of candidate papers before selecting the most relevant ones.
- Removes duplicate papers using DOI, arXiv ID, URL, title, and abstract similarity.
- Uses Crossref to retrieve and validate research paper metadata.
- Applies **hybrid ranking** using:
  - TF-IDF for lexical similarity (keyword matching).
  - Embeddings from the Gemini API (or a local FastEmbed model) for semantic similarity (contextual meaning).
- Combines lexical and semantic scores using weighted ranking or Reciprocal Rank Fusion (RRF).
- Applies K-Means clustering to group related research papers into themes.
- Evaluates clustering quality using silhouette score and shuffled-data comparisons.
- Prepares a research overview containing relevant papers and identified themes.

**Output:** Ranked research papers, research themes, and an initial research overview.

### Agent 2: Analysis Agent – Literature Analysis

**Purpose:** Analyse the retrieved research papers and identify important findings, trends, and research gaps.

**Working:**

- Receives the research papers and research overview from the Research Agent.
- Compares different papers based on their methodologies, approaches, and findings.
- Identifies common findings and recurring patterns across the literature.
- Analyses similarities and differences between research approaches.
- Identifies emerging trends and developments in the research area.
- Highlights limitations of existing studies.
- Identifies research gaps and areas that require further investigation.

**Output:** Structured literature analysis containing common findings, research trends, limitations, and research gaps.

### Agent 3: Decision Agent – Claim Verification

**Purpose:** Verify the claims and findings generated during the research process using the retrieved research sources.

**Working:**

- Receives the research findings and claims from the previous agents.
- Checks whether each claim is supported by the retrieved research abstracts.
- Validates quotations by matching them against the original abstract text.
- Checks numerical values, percentages, units, and publication years.
- Handles numerical rounding and boundary conditions during verification.
- Identifies unsupported, inconsistent, or incorrectly represented findings.
- Flags claims that require further verification.
- Ensures that an invented quotation is never marked as verified.

**Output:** Verified claims, supporting quotations, and a list of unsupported or questionable findings.

### Agent 4: Writing Agent – Final Report Generation

**Purpose:** Combine the outputs of the previous three agents into a structured research report.

**Working:**

- Receives the research overview, literature analysis, and verification results.
- Organises the findings into a logical report structure.
- Combines common findings, research trends, and identified research gaps.
- Incorporates verified claims and supporting citations.
- Includes relevant metadata checks and verification notes.
- Generates the final report in Markdown format.
- Saves the generated report in the `outputs/` directory.

**Output:** A structured Markdown research report containing literature findings, research gaps, verified claims, and citations.

## 4. Multi-Agent Architecture Summary

The system consists of four specialized agents that execute sequentially.

| Agent | Key | Responsibility |
|---|---|---|
| Research Agent | `ml_discovery` | Searches arXiv and the web, ranks and clusters papers, and prepares the research overview. |
| Analysis Agent | `literature_analyst` | Compares papers, extracts common findings and trends, and identifies research gaps. |
| Decision Agent | `fact_checker` | Verifies claims, quotations, figures, and supporting evidence against retrieved abstracts. |
| Writing Agent | `report_writer` | Combines the outputs into a structured Markdown report with citations. |

## 5. System Workflow Diagram

```text
                 Research Topic
                       |
                       v
                 FastAPI Backend
                       |
                       v
        +------------------------------+
        |        Research Agent        |
        |                              |
        |       Topic Expansion        |
        |      arXiv + Tavily Search   |
        |        Paper Retrieval       |
        |       Duplicate Removal      |
        |         Hybrid Ranking       |
        |       K-Means Clustering     |
        +------------------------------+
                       |
                       v
        +------------------------------+
        |        Analysis Agent        |
        |                              |
        |       Literature Analysis    |
        |       Paper Comparison       |
        |       Common Findings        |
        |       Research Trends        |
        |       Research Gaps          |
        +------------------------------+
                       |
                       v
        +------------------------------+
        |        Decision Agent        |
        |                              |
        |       Claim Verification     |
        |       Quote Validation       |
        |       Numerical Validation   |
        |       Evidence Checking      |
        +------------------------------+
                       |
                       v
        +------------------------------+
        |         Writing Agent        |
        |                              |
        |       Findings Compilation   |
        |       Verified Citations     |
        |       Structured Report      |
        |       Markdown Generation    |
        +------------------------------+
                       |
                       v
             Final Research Report
                       |
                       v
                    outputs/
```

**Overall Workflow:**

Research Topic → Retrieval → Literature Analysis → Claim Verification → Final Report Generation

## 6. Agent Workflow Summary

**Quick flow:** Find → Compare → Check → Write

```mermaid
flowchart TD
    A([Research Topic]) --> B[FastAPI Backend]
    B --> C

    subgraph C["Agent 1: Research Agent (ml_discovery) - FIND"]
        C1[Clean topic] --> C2[Expand topic with Groq LLM]
        C2 --> C3[Search arXiv + Tavily]
        C3 --> C4[Collect larger candidate pool]
        C4 --> C5[Remove duplicates]
        C5 --> C6[Validate metadata with Crossref]
        C6 --> C7[Hybrid ranking: TF-IDF + Embeddings]
        C7 --> C8[K-Means clustering]
        C8 --> C9[Silhouette + shuffled-data check]
    end

    C --> D

    subgraph D["Agent 2: Analysis Agent (literature_analyst) - COMPARE"]
        D1[Compare methods and findings] --> D2[Find common patterns]
        D2 --> D3[Identify trends]
        D3 --> D4[Highlight limitations]
        D4 --> D5[Identify research gaps]
    end

    D --> E

    subgraph E["Agent 3: Decision Agent (fact_checker) - CHECK"]
        E1[Check claims against abstracts] --> E2[Validate quotations]
        E2 --> E3[Validate numbers, units, years]
        E3 --> E4[Flag unsupported claims]
        E4 --> E5[Never mark invented quotes as verified]
    end

    E --> F

    subgraph F["Agent 4: Writing Agent (report_writer) - WRITE"]
        F1[Organise report structure] --> F2[Merge findings, trends, gaps]
        F2 --> F3[Add verified claims + citations]
        F3 --> F4[Add verification notes]
        F4 --> F5[Generate Markdown report]
    end

    F --> G([Final Report saved in outputs/])
```

### Agent 1: Research Agent (`ml_discovery`) – Find

| Step | Action | Tool / Method |
|---|---|---|
| 1 | Clean the topic (remove subtitles and framing words like "The Role of") | Text cleaning |
| 2 | Expand into keywords, synonyms and extra queries | Groq LLM |
| 3 | Search using original and expanded queries | arXiv API + Tavily |
| 4 | Collect a larger candidate pool | `CANDIDATE_POOL_FACTOR` |
| 5 | Remove duplicates | DOI, arXiv ID, URL, title, abstract similarity |
| 6 | Validate and recover metadata | Crossref |
| 7 | Score papers (keyword + meaning) | TF-IDF + Gemini / FastEmbed |
| 8 | Combine scores | Weighted or RRF |
| 9 | Group papers into themes | K-Means |
| 10 | Verify clusters are reliable | Silhouette score + shuffled-data baseline |

**Output:** Ranked papers, research themes, research overview

### Agent 2: Analysis Agent (`literature_analyst`) – Compare

| Step | Action |
|---|---|
| 1 | Receive papers and overview from Agent 1 |
| 2 | Compare methodologies, approaches and findings |
| 3 | Identify common findings and recurring patterns |
| 4 | Analyse similarities and differences between approaches |
| 5 | Identify emerging trends |
| 6 | Highlight limitations of existing studies |
| 7 | Identify research gaps |

**Output:** Common findings, trends, limitations, research gaps

### Agent 3: Decision Agent (`fact_checker`) – Check

| Step | Action |
|---|---|
| 1 | Receive claims and findings from previous agents |
| 2 | Check each claim against retrieved abstracts |
| 3 | Match quotations against original abstract text |
| 4 | Check numbers, percentages, units and years (rounding and boundaries) |
| 5 | Flag unsupported, inconsistent or misrepresented findings |
| 6 | Mark claims needing further verification |
| 7 | Rule: an invented quotation is never marked as verified |

**Output:** Verified claims, supporting quotations, list of questionable findings

### Agent 4: Writing Agent (`report_writer`) – Write

| Step | Action |
|---|---|
| 1 | Receive overview, analysis and verification results |
| 2 | Organise into a logical report structure |
| 3 | Combine findings, trends and research gaps |
| 4 | Add verified claims and citations |
| 5 | Include metadata checks and verification notes |
| 6 | Generate the Markdown report |
| 7 | Save to `outputs/` |

**Output:** Structured Markdown research report with citations

### Quick Revision

| Agent | Role | Core Question |
|---|---|---|
| Research | Librarian | Which papers matter? |
| Analysis | Reviewer | What do they say, and what is missing? |
| Decision | Fact-checker | Is it supported by the sources? |
| Writing | Editor | How do I present it clearly? |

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
- Uses the Gemini API (`gemini-embedding-001`) when `GEMINI_API_KEY` is set.
- Otherwise uses FastEmbed with `sentence-transformers/all-MiniLM-L6-v2`.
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
├── .env                    # API keys and environment variables (local only)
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

- Python 3.10 to 3.13.
- Git.
- Groq API key.
- Tavily API key (for web research).
- Gemini API key (optional, for semantic embeddings without a local model).
- Internet connection.

### 1. Clone the Repository

```bash
git clone https://github.com/RitikaKalia9/Multi-Agent-AI-Research-Assistant.git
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
GEMINI_API_KEY=your_gemini_api_key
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

Configure the required API keys and environment variables in the Render dashboard. On a 512 MB instance, set `GEMINI_API_KEY`, because the local embedding model does not fit in memory.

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
| `FACET_RELATIVE` | `0.5` | Relative relevance threshold for topic facets. |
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
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local model used by FastEmbed (not used with Gemini). |
| `RANKING_METHOD` | `weighted` | Ranking fusion method: `weighted` or `rrf`. |
| `LEXICAL_WEIGHT` | `0.4` | Weight assigned to lexical similarity. |
| `LEXICAL_SATURATION` | `0.25` | Lexical score saturation threshold. |
| `MIN_RELEVANCE` | `0.02` | Minimum lexical relevance threshold. |
| `MIN_SEMANTIC` | `0.20` | Minimum semantic relevance threshold. |
| `LOW_RELEVANCE` | `0.07` | Lexical threshold for flagging low relevance. |
| `LOW_SEMANTIC` | `0.35` | Semantic threshold for flagging low relevance. |
| `LOW_FACET_SEMANTIC` | `0.20` | Minimum semantic score for the weakest topic facet. |
| `DUPLICATE_SIMILARITY` | `0.98` | Abstract similarity threshold for duplicate detection. |

The default semantic thresholds were chosen for the local model. Gemini gives higher similarity scores, so these thresholds need recalibration when Gemini is used.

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
- Semantic ranking falls back to TF-IDF if embeddings are unavailable.
- Clustering is reported as a research theme only when its reliability checks pass.
- Groq and Gemini free-tier rate limits can affect execution time and the number of research runs.
- Running research jobs are held in memory and are lost if the server restarts.

## Important Notes

- Without a Gemini key, the first semantic retrieval run downloads the embedding model (approximately 90 MB).
- FastEmbed uses ONNX Runtime for embedding generation; PyTorch is not required for this embedding pipeline.
- Research papers are processed in memory and are not stored individually on disk.
- Only the final generated report is saved in `outputs/`.
- API keys must never be committed to GitHub.

## Future Improvements

- Recalibrate relevance thresholds for Gemini embeddings.
- Add support for full-text research paper analysis.
- Improve asynchronous task management and recovery.
- Add more research evaluation metrics.
- Expand support for additional scholarly databases.

---

**Multi-Agent AI Research Assistant**  
Automating literature discovery, analysis, verification, and research report generation using collaborative AI agents.
