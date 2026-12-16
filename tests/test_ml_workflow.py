"""Offline tests: real scikit-learn and CrewAI; the LLM and paper search are stand-ins."""
import json
import time

from crewai import BaseLLM
from fastapi.testclient import TestClient

import api
import main
import services.ml_discovery as ml
from config import settings
from services.arxiv_client import Paper, format_references_markdown
from services.report_builder import WRITTEN


def paper(title, abstract, source="arXiv"):
    return Paper("x", title, ["A"], abstract, abs_url="https://arxiv.org/abs/x", source=source)


PAPERS = [
    paper("Graph neural networks for molecules", "Message passing graph networks predict molecular properties."),
    paper("Graph networks in chemistry", "Graph neural networks model molecules and chemistry."),
    paper("Graph transformers for traffic", "Graph neural networks forecast road traffic flow."),
    paper("Traffic forecasting with graphs", "Spatial temporal graph networks for traffic forecasting."),
    paper("Sourdough fermentation", "Yeast and bacteria in bread."),
]


def test_web_paper_accepts_source_field():
    # Regression: Paper() rejected source=..., which made every Tavily search fail
    p = Paper(arxiv_id="", title="T", abstract="A", abs_url="https://x.org/p", source="Web (Tavily)")
    assert p.source == "Web (Tavily)" and Paper("1", "T").source == "arXiv"


def test_discover_searches_every_time_and_stores_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def search(q, max_results):
        calls.append(q)
        return list(PAPERS), ["Tavily search failed (x)"]

    papers, warnings, result = ml.discover("graph neural networks", search)
    assert calls == ["graph neural networks"] and warnings == ["Tavily search failed (x)"]
    assert result["retrieved"] == 4 and result["dropped"] == 1 and result["sources"] == {"arXiv": 5}
    scores = [m["score"] for m in result["matches"]]
    assert scores == sorted(scores, reverse=True) and "Sourdough fermentation" not in [p.title for p in papers]
    assert sorted(n for t in result["themes"] for n in t["papers"]) == [1, 2, 3, 4]
    assert all(t["name"] and t["count"] == len(t["titles"]) for t in result["themes"])
    assert list(tmp_path.iterdir()) == []  # nothing written to disk
    ml.discover("graph neural networks", search)
    assert len(calls) == 2  # no cache: searched again


def test_discover_handles_no_and_few_results():
    papers, warnings, result = ml.discover("anything", lambda q, max_results: ([], ["arXiv unavailable (x)"]))
    assert papers == [] and result["retrieved"] == 0 and not result["themes"] and warnings
    assert "No papers were retrieved" in ml.format_ml_markdown(result)
    one = [paper("Only paper", "A single abstract about graphs.", "Web (Tavily)")]
    papers, _, result = ml.discover("graphs", lambda q, max_results: (one, []))
    assert len(papers) == 1 and len(result["themes"]) == 1 and result["sources"] == {"Web (Tavily)": 1}


def test_references_for_web_and_arxiv_papers():
    web = Paper("", "Web paper", ["site.org"], abs_url="https://site.org/p", source="Web (Tavily)")
    arx = Paper("2001.1v1", "Arxiv paper", ["A"], abs_url="https://arxiv.org/abs/2001.1v1",
                pdf_url="https://arxiv.org/pdf/2001.1v1")
    text = format_references_markdown([arx, web])
    assert "arXiv:2001.1v1" in text and "[PDF]" in text
    assert "[2] site.org (year unavailable). Web paper." in text and "Venue unavailable" in text


REPORT = "# Graph Networks\n\n" + "\n\n".join(
    f"## {name}\n\nGraph neural networks model molecules [1]." for name in WRITTEN)


class FakeLLM(BaseLLM):
    """Answers each stage in the format that stage requires."""

    def call(self, messages, *args, **kwargs):
        text = str(messages)
        if "You validate topics" in text:
            return '{"valid": true, "reason": "", "suggestion": ""}'
        if "Reply with ONLY this JSON" in text:
            return json.dumps({"claims": [{
                "claim": "Graph neural networks predict molecular properties.", "papers": [1],
                "status": "verified", "quote": "networks predict molecular properties"}]})
        if "Write the research report" in text:
            return REPORT
        return "Stand-in output [1]."


def test_four_agent_run(tmp_path, monkeypatch):
    fake = lambda *a, **k: FakeLLM(model="fake")
    monkeypatch.setattr(main, "get_llm", fake)
    monkeypatch.setattr(api, "get_llm", fake)
    monkeypatch.setattr(settings, "STAGE_DELAY_SECONDS", 0)
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    mixed = PAPERS[:3] + [paper("Web graph survey", "Graph neural networks survey.", "Web (Tavily)")]
    monkeypatch.setattr(api, "search_papers", lambda q, max_results: (mixed, []))
    api._jobs.clear()

    crew = main.build_crew()
    assert [t.agent.role for t in crew.tasks][0] == "ML Research Discovery Agent"
    assert len(crew.tasks) == 4 and len(crew.agents) == 4

    client = TestClient(api.app)
    job_id = client.post("/api/research", json={"topic": "graph neural networks"}).json()["job_id"]
    for _ in range(300):
        job = client.get(f"/api/research/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert job["status"] == "completed", job["error"]
    order = [e["agent"] for e in job["events"] if e["message"] == "Finished"]
    assert order == api.AGENT_KEYS and len(order) == 4 and order[0] == "ml_discovery"
    assert "## Fact-Checking Results" in job["report_markdown"] and job["ml"]["retrieved"] == 4
    assert job["ml"]["sources"] == {"arXiv": 3, "Web (Tavily)": 1}
