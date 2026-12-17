"""FastAPI backend connecting the web UI to the CrewAI research workflow."""

import os

# Keep CrewAI telemetry quiet when running in a background thread
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import copy
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config.llm_config import ConfigError, get_llm
from config import settings
from main import build_crew, crew_inputs, explain_error, pause_between_stages, save_report
from services.paper_search import search_papers
from services.query_expansion import clean_topic, expand_topic
from services.ml_discovery import discover
from services.report_builder import build_report
from services.topic_validator import TopicCheckUnavailable, TopicError, validate_topic

# Keys must match AGENTS[].key in frontend/js/config.js (pipeline order)
AGENT_KEYS = ["ml_discovery", "literature_analyst", "fact_checker", "report_writer"]

# CrewAI agent role -> UI key
ROLE_TO_KEY = {
    "ML Research Discovery Agent": "ml_discovery",
    "Literature Analyst": "literature_analyst",
    "Fact Checker": "fact_checker",
    "Research Report Writer": "report_writer",
}

WORKING_MESSAGE = {
    "ml_discovery": "Analysing the papers and drafting the research overview…",
    "literature_analyst": "Comparing papers and identifying gaps…",
    "fact_checker": "Assessing claims for support and consistency…",
    "report_writer": "Writing the final report…",
}


FRONTEND_ORIGINS = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "https://multi-agent-ai-research-assistant-1-7tbb.onrender.com",
]

MAX_JOBS = 20

app = FastAPI(title="Agentic Research Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip()
        for o in os.getenv("ALLOWED_ORIGINS", "").split(",")
        if o.strip()
    ] or FRONTEND_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


_jobs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()
_worker: Optional[threading.Thread] = None  # a timed-out run may still be finishing


class JobTimeout(RuntimeError):
    pass


def _expire(job: Dict[str, Any]) -> None:
    """Mark a run that passed its deadline as failed."""
    if job["status"] in ("queued", "running") and time.monotonic() > job["deadline"]:
        running = next((k for k in AGENT_KEYS if job["agents"][k]["status"] == "running"), None)
        if running:
            _set_agent(job, running, "failed", "Timed out")
        job["status"] = "failed"
        job["error"] = (f"The research run exceeded {settings.JOB_TIMEOUT_SECONDS} seconds. "
                        "Try fewer papers or raise JOB_TIMEOUT_SECONDS.")
        _event(job, "Run timed out", running)


def _busy() -> bool:
    for job in _jobs.values():
        _expire(job)
    return (any(j["status"] in ("queued", "running") for j in _jobs.values())
            or (_worker is not None and _worker.is_alive()))


# ------------------------------------------------------------ job helpers

def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def _job(job_id: str):
    """Locked access to one job dict."""
    with _lock:
        yield _jobs[job_id]


def _new_job(topic: str, description: str, limit: int, query: str) -> Dict[str, Any]:
    return {
        "status": "queued",
        "topic": topic,
        "description": description,
        "agents": {
            k: {"status": "idle", "progress": None, "message": ""} for k in AGENT_KEYS
        },
        "papers": [],
        "limit": limit,
        "query": query,  # search text (may carry a spelling correction)
        "source_counts": {},
        "warnings": [],
        "fact_check": [],
        "report_issues": [],
        "deadline": time.monotonic() + settings.JOB_TIMEOUT_SECONDS,
        "ml": None,
        "report_markdown": "",
        "events": [],
        "error": None,
        "output_file": None,
        "created": _now(),
    }


def _event(job: Dict[str, Any], message: str, agent: str = None) -> None:
    job["events"].append({"time": _now(), "agent": agent, "message": message})


def _set_agent(job: Dict[str, Any], key: str, status: str, message: str = "") -> None:
    a = job["agents"][key]
    a["status"] = status
    a["progress"] = 100 if status == "completed" else None  # None = indeterminate bar
    a["message"] = message


def _prune_jobs() -> None:
    finished = [k for k, j in _jobs.items() if j["status"] in ("completed", "failed")]
    while len(_jobs) > MAX_JOBS and finished:
        _jobs.pop(finished.pop(0), None)


# ----------------------------------------------------------------- worker

def _run_job(job_id: str, topic: str, description: str) -> None:
    # The optional description steers the agents; arXiv is searched with the pure topic
    agent_topic = f"{topic} (focus: {description})" if description else topic
    fact_results: list = []

    def check_deadline(job) -> None:
        _expire(job)
        if job["status"] == "failed":
            raise JobTimeout(job["error"])

    def on_task_done(output) -> None:
        """Called by CrewAI when each task finishes."""
        if not (output.raw or "").strip():
            raise RuntimeError("An agent returned an empty result.")
        with _job(job_id) as j:
            check_deadline(j)
            key = ROLE_TO_KEY.get(getattr(output, "agent", None))
            if key is None:  # fallback: first agent not completed yet
                key = next(
                    (k for k in AGENT_KEYS if j["agents"][k]["status"] != "completed"),
                    None,
                )
            if key is None:
                return
            i = AGENT_KEYS.index(key)
            last = i == len(AGENT_KEYS) - 1
            _set_agent(
                j, key, "completed",
                "Final report produced" if last else "Output passed to the next agent",
            )
            _event(j, "Finished", key)
            if key == "fact_checker":
                j["fact_check"] = list(fact_results)
                flagged = sum(r["status"] != "Verified" for r in fact_results)
                j["agents"][key]["message"] = (
                    f"Checked {len(fact_results)} claims; {flagged} not fully verified")
            if not last:
                nxt = AGENT_KEYS[i + 1]
                _set_agent(j, nxt, "running", WORKING_MESSAGE[nxt])
                _event(j, "Started", nxt)
        if not last:
            pause_between_stages()

    try:
        with _job(job_id) as j:
            j["status"] = "running"
            limit, query = j["limit"], clean_topic(j["query"])
            _set_agent(j, "ml_discovery", "running", "Searching arXiv and the web…")
            _event(j, f"Searching arXiv and the web for: {query}", "ml_discovery")

        # --- Phase 2: search arXiv + web, rank and cluster in memory ---
        expansion = None
        if settings.QUERY_EXPANSION:
            with _job(job_id) as j:
                _event(j, "Expanding the topic into related technical terms", "ml_discovery")
            expansion = expand_topic(query, get_llm(temperature=0.0, max_tokens=800))
            if expansion.has_terms:
                with _job(job_id) as j:
                    _event(j, "Related terms: " + "; ".join(expansion.terms[:8]), "ml_discovery")
        papers, warnings, ml = discover(query, search_papers, limit, expansion=expansion)
        counts = ", ".join(f"{k}: {v}" for k, v in ml["sources"].items()) or "none"

        with _job(job_id) as j:
            j["papers"] = [asdict(p) for p in papers]
            j["ml"] = ml
            j["source_counts"] = ml["sources"]
            j["warnings"] = warnings
            _event(j, f"Analysing {len(papers)} papers (fetched {counts})", "ml_discovery")
            for warning in warnings:
                _event(j, f"Warning: {warning}", "ml_discovery")
            check_deadline(j)
            _set_agent(j, "ml_discovery", "running", WORKING_MESSAGE["ml_discovery"])

        if not papers:
            raise RuntimeError("No papers were found. " + "; ".join(warnings))

        # --- Phase 1: the four-agent CrewAI workflow ---
        crew = build_crew(on_task_done, papers, fact_results)
        result = crew.kickoff(inputs=crew_inputs(agent_topic, papers, ml))

        if not (result.raw or "").strip():
            raise RuntimeError("The final report is empty.")
        report, issues = build_report(topic, query, result.raw, papers, ml, fact_results)
        path = save_report(topic, report)

        with _job(job_id) as j:
            check_deadline(j)
            # kickoff() returned successfully, so every stage ran
            for k in AGENT_KEYS:
                if j["agents"][k]["status"] != "completed":
                    _set_agent(j, k, "completed", "Done")
            j["fact_check"] = fact_results
            j["report_issues"] = issues
            j["report_markdown"] = report
            j["output_file"] = str(path)
            j["status"] = "completed"
            _event(j, f"Report saved to {path.name}")

    except Exception as e:  # noqa: BLE001 - report any failure to the UI
        traceback.print_exc()
        with _job(job_id) as j:
            if j["status"] == "failed":  # already reported as timed out
                return
            running = next(
                (k for k in AGENT_KEYS if j["agents"][k]["status"] == "running"), None
            )
            if running:
                _set_agent(j, running, "failed", "Stopped with an error")
            j["status"] = "failed"
            hint = "" if str(e).startswith("No papers") else f" {explain_error(e)}"
            j["error"] = f"{type(e).__name__}: {str(e)[:400]}.{hint}"
            _event(j, "Run failed", running)


# -------------------------------------------------------------- endpoints

class ResearchRequest(BaseModel):
    topic: str
    description: str = ""
    max_papers: Optional[int] = None


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def client_config():
    return {"default_papers": settings.DEFAULT_PAPER_LIMIT,
            "min_papers": settings.MIN_PAPER_LIMIT,
            "max_papers": settings.MAX_PAPER_LIMIT}


BUSY = "Another research run is already in progress. Please wait for it to finish."


@app.post("/api/research")
def start_research(req: ResearchRequest):
    global _worker
    topic = " ".join(req.topic.split())
    description = " ".join(req.description.split())

    if not topic:
        raise HTTPException(status_code=400, detail="Enter a research topic.")
    if len(topic) < 2:  # "AI" and "ML" are valid
        raise HTTPException(status_code=400, detail="Topic must be at least 2 characters.")
    if len(topic) > 200:
        raise HTTPException(status_code=400, detail="Topic must be at most 200 characters.")
    if len(description) > 1000:
        raise HTTPException(status_code=400, detail="Description must be at most 1000 characters.")

    # Do not spend LLM tokens on validation while a run is active
    with _lock:
        if _busy():
            raise HTTPException(status_code=409, detail=BUSY)

    # Fail fast on a missing/placeholder Groq key, then check the topic
    try:
        llm = get_llm(temperature=0.0, max_tokens=600)
        suggestion = validate_topic(topic, llm)
    except ConfigError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except TopicCheckUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except TopicError as e:
        raise HTTPException(status_code=400, detail=str(e))

    with _lock:
        # One run at a time: respects arXiv's request limits and Groq's rate limits
        if _busy():
            raise HTTPException(status_code=409, detail=BUSY)
        job_id = uuid.uuid4().hex[:12]
        _jobs[job_id] = _new_job(topic, description, settings.clamp_limit(req.max_papers),
                                 suggestion or topic)
        _prune_jobs()
        _worker = threading.Thread(
            target=_run_job, args=(job_id, topic, description), daemon=True
        )
        _worker.start()
    return {"job_id": job_id, "suggestion": suggestion}


@app.get("/api/research/{job_id}")
def get_research(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        _expire(job)
        return copy.deepcopy(job)
