"""Offline tests for validation, retrieval, ranking, clustering, verification and errors."""
import json
import time

import pytest
from fastapi.testclient import TestClient

import api
import services.ml_discovery as ml
import services.paper_search as ps
from config import settings
from services.arxiv_client import ArxivError, Paper, format_papers_for_prompt
from services.claim_verifier import audit_report, verify_claim, verify_fact_check
from services.metadata import extract_doi, titles_match
from services.report_builder import WRITTEN, build_report
from services.topic_validator import (TopicCheckUnavailable, TopicError, local_suggestion,
                                      validate_topic)
from tests.test_ml_workflow import REPORT, FakeLLM


class Judge:
    def __init__(self, reply):
        self.reply = reply

    def call(self, prompt):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


YES = Judge('{"valid": true, "reason": "", "suggestion": ""}')


# ------------------------------------------------------------ topic validation
@pytest.mark.parametrize("topic", [
    "Machine Learning in Healthcare", "Machne Learning in Healthcare", "Artificial Inteligence",
    "Deep Learnng", "Quantum Computng", "Applications of CNN in Medical Imaging",
    "RAG", "AI", "LLM agents", "photosynthesis"])
def test_local_layer_accepts_typos_and_terms(topic):
    validate_topic(topic, YES)


@pytest.mark.parametrize("topic", ["", "   ", "12345", "Cup", "Banana Table", "asdfghjkl",
                                   "of the and", "!!!"])
def test_local_layer_rejects_without_llm_opinion(topic):
    with pytest.raises(TopicError):
        validate_topic(topic, YES)


def test_llm_decides_meaning_and_suggestions():
    with pytest.raises(TopicError, match="unrelated"):
        validate_topic("purple seven window", Judge('{"valid": false, "reason": "unrelated words"}'))
    assert local_suggestion("Machne Learnng") == "Machine Learning"
    fixed = Judge('{"valid": true, "suggestion": "Quantum Computing"}')
    assert validate_topic("Quantum Computng", fixed) == "Quantum Computing"
    # an LLM may not swap in a different topic
    swapped = Judge('{"valid": true, "suggestion": "Deep sea biology"}')
    assert validate_topic("graph theory", swapped) is None
    for broken in (RuntimeError("429"), "maybe"):
        with pytest.raises(TopicCheckUnavailable):
            validate_topic("graph theory", Judge(broken))


# ------------------------------------------------------------------- retrieval
def make(source, n, prefix):
    return [Paper("", f"{prefix} graph learning study {i}", [], f"Graph learning {i}.",
                  abs_url=f"https://{prefix}.org/{i}", source=source) for i in range(n)]


def setup_sources(monkeypatch, arxiv, web):
    def fake_arxiv(topic, max_results):
        if isinstance(arxiv, Exception):
            raise arxiv
        return arxiv[:max_results]

    def fake_web(topic, key, max_results):
        if isinstance(web, Exception):
            raise web
        return web[:max_results]

    monkeypatch.setenv("TAVILY_API_KEY", "k")
    monkeypatch.setattr(settings, "METADATA_LOOKUP", False)
    monkeypatch.setattr(ps, "search_arxiv", fake_arxiv)
    monkeypatch.setattr(ps, "search_tavily", fake_web)


@pytest.mark.parametrize("n_arxiv,n_web,expected", [
    (30, 30, (10, 10)), (30, 4, (16, 4)), (3, 30, (3, 17)), (2, 3, (2, 3))])
def test_twenty_papers_with_shortfall_filled(monkeypatch, n_arxiv, n_web, expected):
    setup_sources(monkeypatch, make("arXiv", n_arxiv, "a"), make("Web (Tavily)", n_web, "w"))
    papers, _ = ps.search_papers("graph learning", max_results=20)
    got = (sum(p.source == "arXiv" for p in papers), sum(p.source != "arXiv" for p in papers))
    assert got == expected


def test_one_source_failing(monkeypatch):
    setup_sources(monkeypatch, ArxivError("down"), make("Web (Tavily)", 30, "w"))
    papers, warnings = ps.search_papers("graph learning", max_results=20)
    assert len(papers) == 20 and "arXiv unavailable" in warnings[0]
    setup_sources(monkeypatch, make("arXiv", 30, "a"), OSError("boom"))
    papers, warnings = ps.search_papers("graph learning", max_results=20)
    assert len(papers) == 20 and "Tavily search failed" in warnings[0]


def test_duplicates_by_doi_arxiv_url_and_title():
    base = Paper("2401.00001v2", "A Study of Graphs", doi="10.1/ABC", abs_url="https://arxiv.org/abs/2401.00001v2")
    repeats = [
        Paper("", "Other 1", doi="10.1/abc", abs_url="https://x.org/1"),
        Paper("", "Other 2", abs_url="https://arxiv.org/pdf/2401.00001v1"),
        Paper("", "Other 3", abs_url="http://www.arxiv.org/abs/2401.00001v2/"),
        Paper("", "A study of graphs!", abs_url="https://y.org/2"),
    ]
    assert ps.deduplicate([base] + repeats) == [base]


def test_metadata_helpers():
    assert extract_doi("https://link.springer.com/article/10.1007/s001-020-1") == "10.1007/s001-020-1"
    assert extract_doi("https://www.nature.com/articles/s41591-020-0001-1") == "10.1038/s41591-020-0001-1"
    assert extract_doi("https://pmc.ncbi.nlm.nih.gov/articles/PMC123/") == ""
    assert titles_match("Deep Learning: A Review", "Deep learning - a review")
    assert not titles_match("Deep learning in radiology", "Deep learning in oncology")


# -------------------------------------------------------- ranking / clustering
def corpus(n):
    topics = ["medical image segmentation tumour", "clinical notes language generation",
              "drug molecule discovery chemistry"]
    return [Paper("", f"Healthcare {topics[i % 3]} {i}", [], f"Healthcare {topics[i % 3]} experiments.")
            for i in range(n)]


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 8, 20, 40])
def test_clustering_at_every_size(n):
    papers, themes, info = ml.analyse("healthcare", corpus(n))
    assert len(papers) == n
    assert sum(t["count"] for t in themes) == sum(not p.low_relevance for p in papers)
    assert all(t["count"] and t["name"] for t in themes)
    if info["silhouette"] is not None:
        assert len(themes) > 1 and all(t["count"] >= 2 for t in themes)


def test_low_relevance_is_flagged_not_clustered(monkeypatch):
    monkeypatch.setattr(settings, "EXCLUDE_LOW_RELEVANCE", False)  # flag-only mode
    monkeypatch.setattr(settings, "MIN_RELEVANCE", 0.0)
    papers = corpus(6) + [Paper("", "Sourdough", [], "Bread yeast fermentation in healthcare kitchens "
                                + "flour water salt oven crust crumb starter hydration proofing " * 3)]
    ranked, themes, info = ml.analyse("healthcare medical image segmentation", papers)
    bread = next(i for i, p in enumerate(ranked, 1) if p.title == "Sourdough")
    assert ranked[bread - 1].low_relevance and all(bread not in t["papers"] for t in themes)
    assert info["warnings"]


def test_prompt_budget_keeps_figures():
    long = "We study quality. " + "Filler sentence without any figures here. " * 40 + "It made 2,999 checks."
    text = format_papers_for_prompt([Paper("", "T", [], long) for _ in range(20)], 8000)
    assert len(text) < 11000 and text.count("2,999") == 20


# ------------------------------------------------------------ claim verification
SOURCE = [Paper("", "ML-DQA framework", ["A Author"],
                "The framework generated 2,999 quality checks and 24 quality reports. "
                "Accuracy improved by 12% on the held-out set.", published="2024-01-01")]
QUOTE = "generated 2,999 quality checks and 24 quality reports"


def check(claim, status="verified", quote=QUOTE, cited=(1,)):
    return verify_claim(claim, status, list(cited), quote, SOURCE)


def test_numerical_errors_are_caught():
    bad = check("The ML-DQA framework generated approximately 3,000 quality reports.")
    assert bad["status"] == "Contradictory" and "24 quality report" in bad["note"]
    assert check("The framework generated 2,999 quality reports.")["status"] == "Contradictory"
    assert check("The framework generated 24 quality reports.")["status"] == "Verified"
    assert check("The framework generated 2,999 quality checks.")["status"] == "Verified"
    assert check("The framework generated about 3,000 quality checks.")["status"] == "Partially supported"
    assert check("Accuracy improved by 40%.", quote="Accuracy improved by 12% on the held-out set"
                 )["status"] == "Unsupported"


def test_llm_opinion_alone_never_verifies():
    assert check("The framework is widely used.", quote="")["status"] == "Unsupported"
    invented = check("The framework made quality checks.", quote="an invented supporting passage here")
    assert invented["status"] != "Verified"  # a made-up quote can never verify, whatever the abstract says
    assert check("Deep learning cures every disease.", quote="an invented supporting passage here"
                 )["status"] == "Unsupported"
    assert check("Deep learning is popular.", cited=())["status"] == "Unsupported"
    assert check("The framework made checks.", cited=(7,))["status"] == "Unsupported"
    assert check("The framework made quality checks.", status="contradictory")["status"] == "Contradictory"
    with pytest.raises(ValueError):
        verify_fact_check("all good!", SOURCE)


def test_report_audit_and_citation_consistency():
    body = ("It produced 3,000 quality reports [1].\nOthers agree [9].\nCosts fell 30%.\n"
            "It used GPT-4 and COVID-19 data [1].")
    marked, issues = audit_report(body, SOURCE)
    assert len(issues) == 3 and "[9]" not in marked and marked.count("[Needs verification]") == 3
    written = REPORT.replace("molecules [1]", "quality [1][5]")
    _, _, ml_result = ml.discover("quality framework", lambda q, max_results: (SOURCE[:], []))
    report, issues = build_report("t", "t", written, SOURCE, ml_result,
                                  [check("The framework generated 24 quality reports.")])
    headings = [line[3:] for line in report.splitlines() if line.startswith("## ")]
    assert headings == WRITTEN[:3] + ["Research Methodology"] + WRITTEN[3:-1] + [
        "Fact-Checking Results", "Conclusion", "References"]
    body = report.split("## Fact-Checking")[0]
    assert "[5]" not in body and issues and "[1] A Author (2024)" in report


# ------------------------------------------------------------- API / failures
def run(client, **extra):
    response = client.post("/api/research", json={"topic": "graph learning", **extra})
    assert response.status_code == 200, response.text
    for _ in range(300):
        job = client.get(f"/api/research/{response.json()['job_id']}").json()
        if job["status"] in ("completed", "failed"):
            if api._worker:
                api._worker.join(10)
            return job
        time.sleep(0.1)


def patch(monkeypatch, tmp_path, llm, search):
    import main
    fake = lambda *a, **k: llm
    monkeypatch.setattr(main, "get_llm", fake)
    monkeypatch.setattr(api, "get_llm", fake)
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(api, "search_papers", search)
    monkeypatch.setattr(settings, "STAGE_DELAY_SECONDS", 0)
    api._jobs.clear()
    return TestClient(api.app)


def found(q, max_results):
    return make("arXiv", 6, "a"), []


def test_api_rejects_invalid_topic_before_any_job(monkeypatch, tmp_path):
    client = patch(monkeypatch, tmp_path, FakeLLM(model="fake"), found)
    for topic in ("12345", "Banana Table", "asdfghjkl"):
        assert client.post("/api/research", json={"topic": topic}).status_code == 400
    assert not api._jobs


def test_failures_never_report_success(monkeypatch, tmp_path):
    client = patch(monkeypatch, tmp_path, FakeLLM(model="fake"), lambda q, max_results: ([], ["down"]))
    job = run(client)
    assert job["status"] == "failed" and "No papers" in job["error"]

    class BadChecker(FakeLLM):
        def call(self, messages, *args, **kwargs):
            if "Reply with ONLY this JSON" in str(messages):
                return "Looks fine to me."
            return super().call(messages, *args, **kwargs)

    client = patch(monkeypatch, tmp_path, BadChecker(model="fake"), found)
    job = run(client, max_papers=999)
    assert job["status"] == "failed" and job["limit"] == settings.MAX_PAPER_LIMIT
    assert job["agents"]["fact_checker"]["status"] == "failed" and not job["report_markdown"]


def test_timeout(monkeypatch, tmp_path):
    def slow(q, max_results):
        time.sleep(1.5)
        return found(q, max_results)

    client = patch(monkeypatch, tmp_path, FakeLLM(model="fake"), slow)
    monkeypatch.setattr(settings, "JOB_TIMEOUT_SECONDS", 1)
    job = run(client)
    assert job["status"] == "failed" and "exceeded" in job["error"]
    assert not list(tmp_path.iterdir())
