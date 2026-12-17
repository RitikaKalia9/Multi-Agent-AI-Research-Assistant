
"""Multi-Agent AI Research Assistant: CrewAI + Groq + arXiv (Phase 2)."""

import re
import sys
import time
from datetime import datetime
from pathlib import Path

from crewai import Crew, Process

from agents.fact_checker import create_fact_checker
from agents.literature_analyst import create_literature_analyst
from agents.report_writer import create_report_writer
from agents.ml_discovery import create_ml_discovery_agent
from services.ml_discovery import discover, format_ml_markdown
from tasks.ml_discovery_task import create_ml_discovery_task
from config.llm_config import ConfigError, get_llm
from config import settings
from services.arxiv_client import format_papers_for_prompt
from services.paper_search import search_papers
from services.query_expansion import clean_topic, expand_topic
from services.report_builder import build_report
from services import token_budget  # noqa: F401 - caps the size of every LLM request
from tasks.fact_check_task import create_fact_check_task
from tasks.literature_task import create_literature_task
from tasks.report_task import create_report_task
from services.topic_validator import TopicError, validate_topic

OUTPUT_DIR = Path("outputs")


def build_crew(task_callback=None, papers=None, fact_results=None) -> Crew:
    """Create fresh agents, tasks and the crew (shared Groq model).

    `papers` is the evidence for the fact check; validated claims are put in
    `fact_results`. Output sizes keep each request inside Groq's token limit.
    """

    def llm(max_tokens):
        return get_llm(temperature=0.3, max_tokens=max_tokens)

    discoverer = create_ml_discovery_agent(llm(2000))
    analyst = create_literature_analyst(llm(2500))
    checker = create_fact_checker(llm(2500))
    writer = create_report_writer(llm(2800))

    ml_task = create_ml_discovery_task(discoverer)
    literature_task = create_literature_task(analyst, context=[ml_task])
    fact_check_task = create_fact_check_task(
        checker, [ml_task, literature_task], papers, fact_results
    )
    report_task = create_report_task(
        writer, context=[ml_task, literature_task, fact_check_task]
    )
    tasks = [ml_task, literature_task, fact_check_task, report_task]

    # Attach callback to all tasks if provided
    if task_callback is not None:
        for t in tasks:
            t.callback = task_callback

    return Crew(
        agents=[discoverer, analyst, checker, writer],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
    )


def crew_inputs(topic: str, papers, ml) -> dict:
    """Values interpolated into the task descriptions, sized to the token budget."""
    budget = settings.PROMPT_PAPER_CHARS
    return {
        "topic": topic,
        "papers": format_papers_for_prompt(papers, budget),
        "evidence": format_papers_for_prompt(papers, int(budget * 0.9)),
        "paper_index": "\n".join(f"[{i}] {p.title}" for i, p in enumerate(papers, 1)),
        "ml_results": format_ml_markdown(ml),
    }


def pause_between_stages() -> None:
    """Spread the agents out so the per-minute token limit can recover."""
    time.sleep(settings.STAGE_DELAY_SECONDS)


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:50] or "report"


def save_report(topic: str, content: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = OUTPUT_DIR / f"{slugify(topic)}_{stamp}.md"
    path.write_text(content, encoding="utf-8")
    return path


def explain_error(e: Exception) -> str:
    msg = str(e).lower()

    # Checked first: Groq reports an oversized request as a "rate limit" error too
    if "413" in msg or "request too large" in msg:
        return ("A single request exceeded your Groq token limit. Check LLM_TPM_LIMIT in .env "
                "matches your plan, or request fewer papers.")

    if ("rate" in msg and "limit" in msg) or "429" in msg:
        return (
            "Groq rate limit reached. Wait about a minute and run again, "
            "or choose a shorter topic."
        )

    if "401" in msg or "invalid api key" in msg or "authentication" in msg:
        return "Invalid Groq API key. Check GROQ_API_KEY in your .env file."

    if "guardrail" in msg or "validation after" in msg:
        return "An agent did not return a usable result. Please run again."

    if "decommissioned" in msg or ("model" in msg and "not found" in msg):
        return "Model unavailable. Update GROQ_MODEL in .env (see Groq docs)."

    if "connection" in msg or "timeout" in msg:
        return "Network problem. Check your internet connection and retry."

    return "Unexpected failure. See the error above."


def fetch_papers(topic: str, limit: int = None, expansion=None):
    """Search arXiv and the web. Never stops if only one source fails."""

    print("\n[Phase 2] Searching arXiv and the web for papers...")

    papers, warnings, ml = discover(topic, search_papers, limit, expansion=expansion)

    for warning in warnings:
        print(f"[SEARCH WARNING] {warning}")

    print(f"[Phase 2] Analysing {len(papers)} papers:")
    for i, p in enumerate(papers, start=1):
        flag = " - LOW RELEVANCE" if p.low_relevance else ""
        sem = "n/a" if p.semantic is None else f"{p.semantic:.2f}"
        print(f"  [{i}] {p.title} ({p.source}, {p.published}) "
              f"hybrid={p.relevance:.2f} lexical={p.lexical:.2f} semantic={sem}{flag}")

    return papers, ml


def run_once(topic: str) -> bool:

    try:
        llm = get_llm(temperature=0.0, max_tokens=600)
        suggestion = validate_topic(topic, llm)
    except ConfigError as e:
        print(f"\n[CONFIG ERROR] {e}")
        return False
    except TopicError as e:
        print(f"\n[INVALID TOPIC] {e}")
        return False

    query = clean_topic(suggestion or topic)
    if suggestion:
        print(f"Did you mean: {suggestion}? (used for searching only)")

    expansion = None
    if settings.QUERY_EXPANSION:
        print("\n[Phase 2] Expanding the topic into related terms...")
        expansion = expand_topic(query, get_llm(temperature=0.0, max_tokens=800))
        if expansion.has_terms:
            print(f"  Terms: {'; '.join(expansion.terms)}")
            print(f"  Extra queries: {'; '.join(expansion.queries)}")

    papers, ml = fetch_papers(query, expansion=expansion)
    if not papers:
        print("\n[ERROR] No papers were found, so no report can be written.")
        return False

    print(f"\nStarting workflow for topic: {topic}\n")

    fact_results = []
    try:
        crew = build_crew(lambda _: pause_between_stages(), papers, fact_results)
        result = crew.kickoff(inputs=crew_inputs(topic, papers, ml))
        if any(not (out.raw or "").strip() for out in result.tasks_output):
            raise RuntimeError("An agent returned an empty result.")
    except Exception as e:
        print(f"\n[EXECUTION ERROR] {type(e).__name__}: {e}")
        print(f"Hint: {explain_error(e)}")
        return False

    report, _ = build_report(topic, query, result.raw, papers, ml, fact_results)

    print("\n===== FINAL RESEARCH REPORT =====\n")
    print(report)

    path = save_report(topic, report)

    print(f"\nReport saved to: {path.resolve()}")

    return True


def main() -> None:

    print("=== Multi-Agent AI Research Assistant ===")
    print("Type 'quit' to exit.\n")

    while True:

        try:
            topic = input("Enter a research topic: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            sys.exit(0)

        if topic.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            break

        if not topic:
            print("Please enter a topic.\n")
            continue

        run_once(topic)

        print("\n" + "=" * 50 + "\n")


if __name__ == "__main__":
    main()
