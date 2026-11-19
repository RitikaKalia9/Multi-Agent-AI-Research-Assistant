"""Phase 2 test: check the arXiv integration alone (no agents, no Groq)."""

import sys

from services.arxiv_client import (
    ArxivError,
    extract_keywords,
    format_papers_for_prompt,
    format_references_markdown,
    search_arxiv,
)


def main() -> None:
    topic = input("Enter a research topic: ").strip()
    if not topic:
        topic = "Applications of Generative AI in Healthcare"
        print(f"Using default topic: {topic}")

    print(f"\nKeywords used: {extract_keywords(topic)}")
    print("Searching arXiv (this takes a few seconds due to polite delays)...\n")

    try:
        papers = search_arxiv(topic, max_results=8)
    except ArxivError as e:
        print(f"[ARXIV ERROR] {e}")
        sys.exit(1)

    if not papers:
        print("No relevant papers found. Try a broader topic.")
        sys.exit(0)

    print(f"Found {len(papers)} relevant papers.\n")
    print("===== PROMPT FORMAT =====\n")
    print(format_papers_for_prompt(papers))
    print("\n===== REFERENCES FORMAT =====\n")
    print(format_references_markdown(papers))

    print("\n===== FIELD CHECK =====")
    for i, p in enumerate(papers, start=1):
        print(
            f"[{i}] relevance={p.relevance:.2f} | authors={len(p.authors)} | "
            f"date={p.published} | cats={len(p.categories)} | "
            f"doi={'yes' if p.doi else 'no'} | pdf={'yes' if p.pdf_url else 'no'}"
        )


if __name__ == "__main__":
    main()