"""Regression tests for the five review findings (clustering, fact-check false positives,
paper metadata, relevance, report consistency).

Offline. Papers are SYNTHETIC fixtures written for these tests (the figures mirror the cases
in the review, but the abstracts are not the real ones). Network lookups are replaced by stubs.
"""
import numpy as np
import pytest

import services.metadata as md
import services.ml_discovery as ml
from config import settings
from services.arxiv_client import Paper, format_references_markdown
from services.claim_verifier import audit_report, check_numbers, check_years, numbers, verify_claim
from services.query_expansion import Expansion, derive_facets
from services.report_builder import build_report
from tests.test_hybrid_ranking import ConceptEncoder, paper
from tests.test_ml_workflow import REPORT

REVIEW = ("Systematic reviews show that 87.6% of recent GenAI studies use the technology to assist "
          "services through knowledge access, collation, and filtering. The review covers studies "
          "published between 2020 and 2023.")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Metadata lookups must never reach the network from a test."""
    def refuse(*args, **kwargs):
        raise OSError("network disabled in tests")
    monkeypatch.setattr(md, "_page_html", refuse)


# ---------------------------------------------------------------- 2. no false positives
@pytest.mark.parametrize("claim", [
    "Over 87% of recent GenAI studies use the technology for knowledge access.",
    "More than 87 % of recent GenAI studies use the technology for knowledge access.",
    "**> 87 %** of recent GenAI studies use the technology for knowledge access.",
    "At least 87% of recent GenAI studies use the technology for knowledge access.",
    "About 88% of recent GenAI studies use the technology for knowledge access.",
    "87% of recent GenAI studies use the technology for knowledge access.",   # 87.6 cut to 87
    "87.6% of recent GenAI studies use the technology for knowledge access.",
    "Less than 90% of recent GenAI studies use the technology for knowledge access.",
])
def test_bounds_and_rounding_are_not_contradictions(claim):
    assert check_numbers(claim, REVIEW) == []


@pytest.mark.parametrize("claim,status", [
    ("More than 90% of recent GenAI studies use the technology.", "Contradictory"),
    ("Less than 80% of recent GenAI studies use the technology.", "Contradictory"),
    ("87.9% of recent GenAI studies use the technology.", "Contradictory"),   # more precise than the source
    ("Around 90% of recent GenAI studies use the technology.", "Partially supported"),
    ("45% of recent GenAI studies use the technology.", "Unsupported"),
])
def test_real_number_errors_are_still_caught(claim, status):
    assert [s for s, _ in check_numbers(claim, REVIEW)] == [status]


def test_three_d_is_not_a_figure_and_years_are_not_quantities():
    assert numbers("Surveys of 3\u2011D volumetric models and 3-D CNNs and 3D scans") == []
    found = numbers("In 2017, 2,000 patients and 5 studies from 2023\u20112026")
    assert [n["year"] for n in found] == [True, False, False, True, True]


def test_verify_claim_accepts_a_bound_and_corrects_a_slightly_wrong_quote():
    papers = [Paper("", "Review", ["A B"], REVIEW, published="2024-05-01")]
    claim = "Over 87% of recent GenAI studies use the technology to assist services [1]."
    sloppy = "87.6% of recent GenAI studies used the technology to assist services through knowledge access"
    result = verify_claim(claim, "verified", [1], sloppy, papers)
    assert result["status"] == "Verified" and "87.6%" in result["evidence"]
    invented = verify_claim(claim, "verified", [1], "a quote the agent made up entirely here", papers)
    assert invented["status"] != "Verified"


# ---------------------------------------------------------------- 5. years vs metadata
YEARS = [Paper("", f"Paper {i}", ["A"], "text", published=f"{y}-01-01")
         for i, y in enumerate([2023, 2024, 2017, 2020, 2026], 1)]  # [3] is the 2017 paper


def test_years_in_a_multi_citation_sentence_are_checked_against_the_corpus():
    sentence = "Early works (e.g., 2017 GAN image synthesis) gave way to reviews (2023\u20112026) [1][2][4]."
    assert check_years(sentence, YEARS, [1, 2, 4]) == []
    assert [s for s, _ in check_years("Work from 2012 led to this [1][2].", YEARS, [1, 2])] == ["Partially supported"]
    marked, issues = audit_report(sentence, YEARS)
    assert issues == [] and "[Needs verification]" not in marked


def test_a_year_that_contradicts_the_single_cited_paper_is_flagged_with_the_reference_year():
    problems = check_years("The GAN approach appeared in 2019 [3].", YEARS, [3])
    assert len(problems) == 1 and "[3]" in problems[0][1] and "2017" in problems[0][1]
    assert check_years("The GAN approach appeared in 2017 [3].", YEARS, [3]) == []
    assert check_years("The GAN approach appeared in 2017 [3].", YEARS, [3]) == []


# ---------------------------------------------------------------- 3. metadata
def web(title, url, **kw):
    return Paper("", title, [], "An excerpt about generative AI in healthcare.", abs_url=url,
                 source="Web (Tavily)", **kw)


def test_generic_site_titles_are_recognised():
    assert md.is_generic_title("Frontiers", "https://www.frontiersin.org/journals/medicine/articles/x/full")
    assert md.is_generic_title("MDPI", "https://www.mdpi.com/2078-2489/15/5/264")
    assert not md.is_generic_title("Generative AI in healthcare: redefining clinical practice", "https://x.org")


def test_generic_title_is_replaced_by_the_title_of_the_doi_in_the_url(monkeypatch):
    record = {"title": ["Synthetic chest radiographs from <i>generative</i> AI"], "DOI": "10.3389/fmed.2026.1901949",
              "author": [{"given": "Ada", "family": "Lovelace"}], "issued": {"date-parts": [[2026, 3, 2]]},
              "container-title": ["Frontiers in Medicine"]}
    monkeypatch.setattr(md, "_get", lambda url, retries=2: {"message": record})
    p = web("Frontiers", "https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1901949/full",
            doi="10.3389/fmed.2026.1901949")
    md.lookup(p)
    assert p.title == "Synthetic chest radiographs from generative AI"
    assert p.authors == ["Ada Lovelace"] and p.published.startswith("2026") and p.venue == "Frontiers in Medicine"


def test_a_doi_record_for_a_different_paper_is_not_used_for_a_real_title(monkeypatch):
    other = {"title": ["Something else entirely"], "DOI": "10.1/x", "author": [{"given": "X", "family": "Y"}]}
    monkeypatch.setattr(md, "_get", lambda url, retries=2: {"message": other, "items": []})
    p = web("Addressing Data Scarcity in the Medical Domain", "https://www.mdpi.com/2078-2489/15/5/264", doi="10.1/x")
    md.lookup(p)
    assert p.title == "Addressing Data Scarcity in the Medical Domain" and p.authors == []


def test_pubmed_pages_are_resolved_through_europe_pmc(monkeypatch):
    seen = []

    def fake_get(url, retries=2):
        seen.append(url)
        return {"resultList": {"result": [{"title": "Generative AI in Medical Imaging.", "authorString": "Smith J, Doe A.",
                                           "pubYear": "2025", "journalInfo": {"journal": {"title": "Radiology"}},
                                           "doi": "10.1148/x"}]}}
    monkeypatch.setattr(md, "_get", fake_get)
    p = web("Generative Artificial Intelligence in Medical Imaging", "https://pubmed.ncbi.nlm.nih.gov/41404488")
    md.lookup(p)
    assert "EXT_ID%3A41404488" in seen[0]
    assert p.authors == ["Smith J", "Doe A"] and p.published == "2025" and p.venue == "Radiology" and p.doi == "10.1148/x"


def test_lookup_failure_leaves_the_paper_unchanged(monkeypatch):
    def boom(url, retries=2):
        raise OSError("offline")
    monkeypatch.setattr(md, "_get", boom)
    p = web("A real title about generative AI", "https://link.springer.com/article/10.1/x", doi="10.1/x")
    md.lookup(p)
    assert p.authors == [] and p.published == "Unknown"


def test_validate_drops_unrecoverable_titles_fills_arxiv_years_and_lists_gaps():
    bad = web("Frontiers", "https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1/full")
    good = Paper("1709.01872v3", "Synthetic Medical Images from Dual GANs", ["A"], "x", published="Unknown",
                 abs_url="http://arxiv.org/abs/1709.01872v3")
    gap = web("A paper with nothing else known", "https://www.mdpi.com/2078-2489/15/5/264")
    usable, dropped = md.validate([bad, good, gap], today_year=2026)
    assert dropped == [bad] and usable == [good, gap]
    assert good.published == "2017-09" and good.metadata_issues == []
    assert {"authors unavailable", "year unavailable", "venue unavailable", "DOI unavailable"} <= set(gap.metadata_issues)


def test_preprint_year_and_journal_year_are_not_mixed_up_in_the_reference():
    p = Paper("2310.00795v2", "Recent Advances", ["A B"], "x", published="2023-10-01",
              venue="J Digit Imaging. Inform. med. (2026)", abs_url="http://arxiv.org/abs/2310.00795v2")
    ref = format_references_markdown([p])
    assert "(2023)" in ref and "arXiv preprint 2023" in ref and "(2026)" in ref


# ---------------------------------------------------------------- 1. clustering quality
class TwoBlobEncoder:
    """Unit vectors: texts containing 'alpha' go one way, 'beta' the other (+ noise)."""
    model_name = "two-blobs"

    def __init__(self, separation):
        self.separation = separation

    def encode(self, texts):
        rng = np.random.default_rng(0)
        rows = []
        for t in texts:
            base = np.array([1.0, 0.0]) if "alpha" in t else np.array([0.0, 1.0]) if "beta" in t else np.array([1, 1.0])
            noise = rng.normal(size=8)
            rows.append(np.concatenate([base * self.separation, noise]))
        v = np.array(rows)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def blobs():
    return ([paper(f"alpha topic study {i}", f"alpha topic generative healthcare work {i}.") for i in range(6)]
            + [paper(f"beta subject study {i}", f"beta subject generative healthcare work {i}.") for i in range(6)])


def test_weak_clustering_is_not_reported_as_themes(monkeypatch):
    monkeypatch.setattr(settings, "DERIVE_FACETS", False)
    _, themes, info = ml.analyse("generative healthcare", blobs(), encoder=TwoBlobEncoder(0.15))
    # noise alone reaches ~0.33 here, above MIN_SILHOUETTE: only the shuffled-data null exposes it
    assert info["silhouette"] >= settings.MIN_SILHOUETTE and info["silhouette"] <= info["null_silhouette"]
    assert info["cluster_quality"] == "weak" and len(themes) == 1 and themes[0]["count"] == 12
    assert themes[0]["reliable"] is False and any("Weak clustering" in w for w in info["warnings"])


def test_a_score_below_the_floor_is_weak_even_without_the_null(monkeypatch):
    monkeypatch.setattr(settings, "CLUSTER_NULL_RUNS", 0)
    monkeypatch.setattr(settings, "MIN_SILHOUETTE", 0.9)
    _, themes, info = ml.analyse("generative healthcare", blobs(), encoder=TwoBlobEncoder(6.0))
    assert info["cluster_quality"] == "weak" and len(themes) == 1


def test_well_separated_clusters_are_still_reported(monkeypatch):
    monkeypatch.setattr(settings, "DERIVE_FACETS", False)
    _, themes, info = ml.analyse("generative healthcare", blobs(), encoder=TwoBlobEncoder(6.0))
    assert info["cluster_quality"] == "ok" and info["silhouette"] >= settings.MIN_SILHOUETTE
    assert len(themes) == 2 and all(t["reliable"] for t in themes)


def test_report_and_prompt_say_that_weak_clusters_are_not_findings(monkeypatch):
    monkeypatch.setattr(settings, "DERIVE_FACETS", False)
    papers, _, result = ml.discover("generative healthcare", lambda q, max_results: (blobs(), []),
                                    encoder=TwoBlobEncoder(0.15))
    assert result["cluster_quality"] == "weak"
    assert "Do not present any grouping as a research finding" in ml.format_ml_markdown(result)
    report, _ = build_report("t", "t", REPORT, papers, result, [])
    assert "no well-separated themes" in report and "not research themes" in report


# ---------------------------------------------------------------- 4. relevance
def test_topic_parts_are_derived_without_an_llm():
    assert derive_facets("applications of generative ai in healthcare") == ["generative ai", "healthcare"]
    assert derive_facets("Transformer architecture and self attention in healthcare") == [
        "Transformer architecture", "self attention", "healthcare"]
    assert derive_facets("graph neural networks") == []
    assert derive_facets("review of deep learning") == []


GOV = [  # synthetic fixtures
    paper("Generative AI for clinical documentation", "Generative LLM notes for patients in the hospital, clinical care."),
    paper("Diffusion models for medical images", "Generative diffusion synthetic medical image generation for diagnosis."),
    paper("GAN synthetic patient records", "Generative GAN synthetic patient data for hospital healthcare."),
    paper("LLM assistants in healthcare", "Generative LLM assistants for clinical healthcare and patients."),
    paper("Generative AI radiology reports", "Generative LLM drafts radiology reports for patient diagnosis in healthcare."),
    paper("Real-world gaps in AI governance research", "Generative AI governance policy in industry and academia."),
    paper("Baking with sourdough", "Bread yeast flour dough oven."),
]


def test_off_topic_papers_are_excluded_from_the_analysis_and_listed(monkeypatch):
    ranked, _, info = ml.analyse("applications of generative ai in healthcare", list(GOV), encoder=ConceptEncoder())
    titles = [p.title for p in ranked]
    assert "Real-world gaps in AI governance research" not in titles
    assert info["facets"] == ["generative ai", "healthcare"]
    assert any("governance" in e["title"] for e in info["excluded"]) or info["dropped"] >= 1
    assert all(not p.low_relevance for p in ranked)


def test_exclusion_can_be_switched_off_and_never_empties_the_run(monkeypatch):
    monkeypatch.setattr(settings, "EXCLUDE_LOW_RELEVANCE", False)
    ranked, _, _ = ml.analyse("applications of generative ai in healthcare", list(GOV), encoder=ConceptEncoder())
    assert any("governance" in p.title and p.low_relevance for p in ranked)
    monkeypatch.setattr(settings, "EXCLUDE_LOW_RELEVANCE", True)
    few = GOV[5:]  # fewer than MIN_RELEVANT_PAPERS relevant: keep what there is rather than nothing
    ranked, _, _ = ml.analyse("applications of generative ai in healthcare", few, encoder=ConceptEncoder())
    assert ranked


def test_report_lists_excluded_papers_and_metadata_gaps():
    papers, _, result = ml.discover("applications of generative ai in healthcare",
                                    lambda q, max_results: (list(GOV), []), encoder=ConceptEncoder())
    papers[0].metadata_issues = ["authors unavailable"]
    report, _ = build_report("t", "t", REPORT, papers, result, [])
    assert "Excluded as off-topic" in report and "governance" in report
    assert "Metadata check" in report and "[1] authors unavailable" in report


# ---------------------------------------------------------------- second review round
def test_space_grouped_thousands_are_one_figure():
    assert [n["value"] for n in numbers("Review (161/42 459 articles), 87.6 %")] == [161, 42459, 87.6]
    assert [n["year"] for n in numbers("In 2019 123 patients")] == [True, False]


def test_a_period_label_is_checked_against_papers_published_inside_it():
    papers = [Paper("", "P", ["A"], "x", published=f"{y}-01-01") for y in (2019, 2023, 2025)]
    assert check_years("2019\u20112022: proof-of-concept models [1].", papers, [1]) == []
    assert check_years("2023-2024: fairness-aware models [2][2].", papers, [2]) == []
    assert [s for s, _ in check_years("2025-2026: service tools [1].", papers, [1])] == ["Partially supported"]


def test_uncited_figure_points_to_the_paper_that_has_it():
    papers = [Paper("", "Review", ["A"], "Of 161 articles, 141 (87.6%) used GenAI.", published="2024-01-01")]
    _, issues = audit_report("The evidence includes 87.6% of articles using GenAI.", papers)
    assert "without a citation" in issues[0]["problem"] and "[1]" in issues[0]["problem"]


def test_claims_about_the_pipeline_itself_are_not_fact_checked():
    from services.claim_verifier import verify_fact_check
    raw = ('{"claims": [{"claim": "Clustering of literature topics yields a silhouette score of 0.245.", '
           '"papers": [], "status": "verified", "quote": ""}, '
           '{"claim": "The review used GenAI [1].", "papers": [1], "status": "verified", "quote": ""}]}')
    results = verify_fact_check(raw, [Paper("", "R", ["A"], "The review used GenAI widely.")])
    assert [r["claim"] for r in results] == ["The review used GenAI [1]."]


def test_evidence_sentence_does_not_include_the_page_title_or_abstract_label():
    from services.claim_verifier import best_sentence
    papers = [Paper("", "ScoEHR: Generating Synthetic Records", ["A"],
                    "ScoEHR: Generating Synthetic Records Abstract Diffusion models generate synthetic records.")]
    _, sentence, _ = best_sentence("Diffusion models generate synthetic records", papers, [1])
    assert sentence == "Diffusion models generate synthetic records."


def test_a_claim_the_quote_only_half_covers_is_partial():
    papers = [Paper("", "Viewpoint", ["A"], "This Viewpoint discusses safeguarding privacy by using synthetic data "
                    "as a substitute for private health data.", published="2025-01-01")]
    quote = "safeguarding privacy by using synthetic data as a substitute for private health data"
    r = verify_claim("Synthetic data can replace private health records, reducing re-identification risk [1].",
                     "verified", [1], quote, papers)
    assert r["status"] == "Partially supported"


def test_page_citation_tags_fill_missing_fields_only_for_the_same_title(monkeypatch):
    page = ('<meta name="citation_title" content="ScoEHR: Generating Synthetic Electronic Health Records">'
            '<meta name="citation_author" content="Naseer, Muhammad"><meta name="citation_author" content="Ada Lovelace">'
            '<meta name="citation_publication_date" content="2023/04/01">'
            '<meta name="citation_conference_title" content="Proceedings of Machine Learning Research">')
    monkeypatch.setattr(md, "_page_html", lambda url: page)
    monkeypatch.setattr(md, "_get", lambda url, retries=2: (_ for _ in ()).throw(OSError("offline")))
    p = web("ScoEHR: Generating Synthetic Electronic Health Records", "https://proceedings.mlr.press/v219/naseer23a.html")
    md.lookup(p)
    assert p.authors == ["Muhammad Naseer", "Ada Lovelace"] and p.published == "2023"
    assert p.venue == "Proceedings of Machine Learning Research"
    other = web("A completely different title about robots", "https://proceedings.mlr.press/v219/naseer23a.html")
    md.lookup(other)
    assert other.authors == [] and other.published == "Unknown"


def test_topic_part_terms_stop_a_bare_phrase_from_favouring_its_own_wording(monkeypatch):
    """"health care" alone is closest to papers that say 'care'; its related terms must widen it."""
    class Enc:
        model_name = "axes"
        AX = {"genai": ["generative", "diffusion", "gan"], "care": ["care", "mental", "clinical"], "imaging": ["imaging", "scans"],
              "ehr": ["records", "ehr"]}

        def encode(self, texts):
            rows = []
            for t in texts:
                w = t.lower().replace(".", " ").split()
                v = [sum(x in w for x in xs) for xs in self.AX.values()]
                v = np.array(v, float)
                rows.append(v + 1e-3)
            return np.array(rows)
    pool = [paper("Generative AI in mental care", "generative mental care")] + \
           [paper(f"Generative imaging {i}", "generative diffusion imaging scans") for i in range(3)] + \
           [paper(f"Generative records {i}", "generative gan ehr records") for i in range(3)] + \
           [paper("Generative sourdough", "generative dough oven")]
    exp = Expansion("generative ai in health care", terms=["clinical imaging scans", "clinical ehr records"], queries=["q"],
                    facets=["generative diffusion", "care"], used_llm=True)
    monkeypatch.setattr(settings, "DUPLICATE_SIMILARITY", 1.01)  # the stand-in vectors repeat by design
    monkeypatch.setattr(settings, "FACET_TERM_WEIGHT", 0.0)
    score = lambda ranked: max(p.semantic for p in ranked if p.title.startswith("Generative imaging"))
    plain = score(ml.analyse(exp.topic, list(pool), expansion=exp, encoder=Enc())[0])  # Paper objects are reused
    monkeypatch.setattr(settings, "FACET_TERM_WEIGHT", 0.5)
    wide = score(ml.analyse(exp.topic, list(pool), expansion=exp, encoder=Enc())[0])
    assert wide > plain


def test_exclusion_is_capped_so_the_gate_cannot_empty_the_pool(monkeypatch):
    monkeypatch.setattr(settings, "EXCLUDE_MAX_SHARE", 0.25)
    pool = list(GOV) + [paper(f"Generative AI clinical healthcare {i}", "generative LLM clinical healthcare patients")
                        for i in range(3)]
    ranked, _, info = ml.analyse("applications of generative ai in healthcare", pool, encoder=ConceptEncoder())
    assert len(info["excluded"]) <= int(0.25 * len(pool))


def test_report_caps_the_excluded_list():
    result = {"requested": 20, "fetched": 40, "retrieved": 1, "dropped": 0, "sources": {}, "silhouette": None,
              "cluster_quality": "none", "ranking": {}, "themes": [], "matches": [], "expansion": None,
              "excluded": [{"title": f"Off topic {i}"} for i in range(12)]}
    text = md_line = __import__("services.report_builder", fromlist=["_methodology"])._methodology("t", "t", result, [])
    assert "Excluded as off-topic (12;" in text and "Off topic 7" in text and "Off topic 8" not in text
    assert "and 4 more" in text


def test_derived_facets_ignore_articles_and_subtitle():
    from services.query_expansion import derive_facets
    topic = ("The Role of Multi-Agent AI Systems in Automating Software Development: "
             "Architecture, Benefits, Challenges, and Future Research Directions")
    assert derive_facets(topic) == ["Multi-Agent AI Systems", "Automating Software Development"]


def test_clean_topic_keeps_the_core_subject():
    from services.query_expansion import clean_topic
    title = ("**\u201cThe Role of Multi-Agent AI Systems in Automating Software Development: "
             "Architecture, Benefits, Challenges, and Future Research Directions\u201d**")
    assert clean_topic(title) == "Multi-Agent AI Systems in Automating Software Development"
    assert clean_topic("machine learning in healthcare") == "machine learning in healthcare"
    assert clean_topic("Theory of mind in LLMs") == "Theory of mind in LLMs"
