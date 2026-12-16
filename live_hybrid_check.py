"""Live check of the hybrid retrieval on real topics (needs internet, GROQ_API_KEY, ideally TAVILY_API_KEY).

    python live_hybrid_check.py                      # both default topics
    python live_hybrid_check.py "Transformers" --limit 20

For each topic it expands the topic with the LLM, searches arXiv and Tavily, then ranks the SAME
candidate papers twice: with the old TF-IDF-only rule and with the hybrid. Every number printed is
computed from the papers actually retrieved; nothing is simulated. It does not run the four-agent
report (use `python main.py` for that), so it uses very few Groq tokens.
"""

import argparse
import copy

from config import settings
from config.llm_config import get_llm
from services.ml_discovery import analyse, ranking_summary, discover
from services.paper_search import search_papers
from services.query_expansion import expand_topic

TOPICS = ["Transformers", "Application of Generative AI in Healthcare"]


def show(topic: str, limit: int) -> None:
    print("\n" + "=" * 100 + f"\nTOPIC: {topic}\n" + "=" * 100)
    expansion = expand_topic(topic, get_llm(temperature=0.0, max_tokens=800))
    print("Expansion terms  :", "; ".join(expansion.terms) or "(none) " + expansion.warning)
    print("Expansion queries:", "; ".join(expansion.queries) or "(none)")
    print("Topic parts      :", "; ".join(expansion.facets) or "(none: topic scored as a whole)")

    pool, warnings = search_papers(topic, max_results=limit, expansion=expansion)
    for w in warnings:
        print("[warning]", w)
    print(f"Candidate pool: {len(pool)} papers after de-duplication")

    baseline, _, _ = analyse(topic, copy.deepcopy(pool), encoder=None, limit=limit)
    base_titles = {p.title for p in baseline if not p.low_relevance}

    papers, warnings, ml = discover(topic, lambda q, max_results, **kw: (copy.deepcopy(pool), []),
                                    limit, expansion=expansion)
    print("Ranking:", ranking_summary(ml))
    print(f"kept {ml['retrieved']} | dropped as unrelated {ml['dropped']} | "
          f"duplicates removed {ml['duplicates_removed']} | beyond limit {ml['beyond_limit']}\n")
    print(f"{'#':>3} {'hybrid':>6} {'lexical':>7} {'semantic':>8}  {'src':<6} {'TF-IDF-only?':<13} title")
    for n, p in enumerate(papers, 1):
        sem = "n/a" if p.semantic is None else f"{p.semantic:.3f}"
        old = "kept" if p.title in base_titles else "DROPPED/low"
        src = "arXiv" if p.source == "arXiv" else "web"
        flag = "  [LOW]" if p.low_relevance else ""
        parts = "" if not p.facet_scores else "  parts=" + "/".join(f"{x:.2f}" for x in p.facet_scores)
        print(f"{n:>3} {p.relevance:>6.3f} {p.lexical:>7.3f} {sem:>8}  {src:<6} {old:<13} {p.title[:60]}{parts}{flag}")
    rescued = [p for p in papers if p.title not in base_titles and not p.low_relevance]
    print(f"\nPapers the TF-IDF-only rule would have dropped or flagged but the hybrid keeps: {len(rescued)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("topics", nargs="*", default=TOPICS)
    parser.add_argument("--limit", type=int, default=settings.DEFAULT_PAPER_LIMIT)
    args = parser.parse_args()
    for t in args.topics:
        show(t, settings.clamp_limit(args.limit))
