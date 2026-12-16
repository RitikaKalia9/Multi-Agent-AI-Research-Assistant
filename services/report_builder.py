"""Assemble the final report. Facts about the run are written by code, not by the LLM."""

import re

from services.arxiv_client import format_references_markdown, paper_year
from services.claim_verifier import audit_report
from services.ml_discovery import ranking_summary

# Sections written by the Report Writer agent, in final order
WRITTEN = ["Abstract", "Introduction", "Research Overview", "Literature Review",
           "Comparative Analysis of Papers", "Key Findings", "Research Trends",
           "Research Gaps", "Limitations", "Conclusion"]


def _heading_key(line: str) -> str:
    return re.sub(r"^#+\s*(\d+[.)]\s*)?|[*:]", "", line).strip().lower()


def split_sections(text: str):
    """Return (title, {section name: body})."""
    title, sections, current = "", {}, None
    names = {n.lower(): n for n in WRITTEN}
    for line in text.replace("\r", "").split("\n"):
        key = _heading_key(line)
        if line.startswith("#") and key in names:
            current = names[key]
            sections[current] = []
        elif line.startswith("# ") and not title:
            title = line[2:].strip()
        elif current:
            sections[current].append(line)
    return title, {k: "\n".join(v).strip().strip("-").strip() for k, v in sections.items()}


def missing_sections(text: str) -> list:
    title, sections = split_sections(text)
    return ([] if title else ["Title"]) + [n for n in WRITTEN if not sections.get(n)]


def _cell(text) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def _cluster_line(ml) -> str:
    if ml.get("cluster_quality") == "weak":
        null = ml.get("null_silhouette")
        bar = (f"below the {ml.get('min_silhouette')} needed" if ml["silhouette"] < ml.get("min_silhouette", 0)
               else f"no better than the {null} that structureless data of the same size reaches")
        return (f"- Themes: K-Means on the relevant papers found **no well-separated themes** (silhouette "
                f"score {ml['silhouette']}, {bar}). The papers are "
                "therefore treated as one broad theme; the grouping is exploratory and is not a research finding.")
    if ml["silhouette"] is not None:
        return f"- Themes: K-Means on relevant papers (silhouette score {ml['silhouette']})."
    return "- Themes: K-Means on relevant papers (too few or too uniform to split)."


def _metadata_check(papers) -> str:
    flagged = [(n, p) for n, p in enumerate(papers, 1) if p.metadata_issues]
    if not flagged:
        return "- Metadata check: every reference has title, authors, year and venue or DOI."
    items = "; ".join(f"[{n}] " + ", ".join(p.metadata_issues) for n, p in flagged)
    return ("- Metadata check (fields that could not be confirmed from Crossref, Europe PMC or arXiv are "
            f"shown as unavailable in the reference list, not guessed): {items}.")


def _methodology(topic, query, ml, papers=()) -> str:
    sources = ", ".join(f"{k}: {v}" for k, v in ml["sources"].items()) or "none"
    lines = [
        f"- Papers requested: {ml['requested']}; fetched: {ml['fetched']}; "
        f"**analysed: {ml['retrieved']}**; dropped as unrelated: {ml['dropped']}"
        + (f"; duplicates removed: {ml['duplicates_removed']}" if ml.get("duplicates_removed") else "")
        + (f"; candidates beyond the limit: {ml['beyond_limit']}" if ml.get("beyond_limit") else "")
        + ".",
        f"- Papers fetched per source: {sources}.",
        f"- Ranking: {ranking_summary(ml)}.",
        _cluster_line(ml),
        "- Evidence: titles and abstracts or search excerpts only; full texts were not read.",
    ]
    if ml.get("excluded"):
        shown = ml["excluded"][:8]
        more = len(ml["excluded"]) - len(shown)
        lines.append(f"- Excluded as off-topic ({len(ml['excluded'])}; weakest topic part far below the other papers): "
                     + "; ".join(f"\"{e['title']}\"" for e in shown)
                     + (f"; and {more} more" if more else "") + ".")
    lines.append(_metadata_check(papers))
    expansion = ml.get("expansion")
    if expansion and (expansion.get("terms") or expansion.get("queries")):
        queries = "; ".join(f'"{q}"' for q in expansion["queries"])
        lines.append("- Search expansion: the LLM suggested related terms and extra queries to widen "
                     f"the search (search aids only, not evidence). Terms: {'; '.join(expansion['terms'])}. "
                     f"Extra queries: {queries}.")
        if expansion.get("facets"):
            lines.append("- Topic parts a relevant paper should cover (used for the semantic score): "
                         + "; ".join(expansion["facets"]) + ".")
    if query != topic:
        lines.append(f"- The topic as entered was kept; the search used the corrected spelling \"{query}\".")
    return "\n".join(lines)


def _themes(ml) -> str:
    if not ml["themes"]:
        return "### Cluster Themes\n\nNo themes were computed."
    note = ("*Weak clustering: the groups below are not well separated and are shown for transparency only; "
            "they are not research themes.*\n\n" if ml.get("cluster_quality") == "weak" else "")
    rows = ["### Cluster Themes", ""] + ([note.rstrip(), ""] if note else []) + [ "| Theme | Papers | Members | Representative | Mean similarity |",
            "|---|---|---|---|---|"]
    for t in ml["themes"]:
        rows.append(f"| {_cell(t['name'])} | {t['count']} | {''.join(f'[{n}]' for n in t['papers'])} "
                    f"| [{t['representative']}] | {t['relevance']} |")
    return "\n".join(rows)


def _relevance_table(papers) -> str:
    rows = ["### Papers and Relevance", "",
            "| No. | Title | Year | Source | Similarity | Lexical | Semantic |",
            "|---|---|---|---|---|---|---|"]
    for n, p in enumerate(papers, 1):
        flag = " (low)" if p.low_relevance else ""
        semantic = "n/a" if p.semantic is None else p.semantic
        rows.append(f"| [{n}] | {_cell(p.title)} | {paper_year(p) or 'unavailable'} "
                    f"| {p.source} | {p.relevance}{flag} | {p.lexical} | {semantic} |")
    return "\n".join(rows)


def _fact_check(results, issues) -> str:
    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    lines = ["Each claim was checked against the retrieved abstracts. "
             + ", ".join(f"{k}: {v}" for k, v in counts.items()) + ".", ""]
    for r in results:
        refs = "".join(f"[{n}]" for n in r["refs"])
        lines.append(f"- **{r['status']}**: {r['claim']} {refs if refs not in r['claim'] else ''}".rstrip())
        lines.append(f"  Evidence: {r['evidence']}. {r['note']}.")
    lines += ["", "### Automatic Check of This Report", ""]
    if issues:
        lines += [f"- **Flagged**: {i['sentence']} - {i['problem']}." for i in issues]
    else:
        lines.append("No mismatched figures or invalid citation numbers were detected.")
    return "\n".join(lines)


def build_report(topic, query, written, papers, ml, fact_results):
    """Return (markdown, audit issues)."""
    title, sections = split_sections(written)
    issues = []
    for name in WRITTEN:
        sections[name], found = audit_report(sections.get(name, ""), papers)
        issues += found
    sections["Comparative Analysis of Papers"] += "\n\n" + _themes(ml) + "\n\n" + _relevance_table(papers)

    order = WRITTEN[:3] + ["Research Methodology"] + WRITTEN[3:-1] + ["Fact-Checking Results", "Conclusion"]
    sections["Research Methodology"] = _methodology(topic, query, ml, papers)
    sections["Fact-Checking Results"] = _fact_check(fact_results, issues)

    parts = [f"# {title or topic}",
             "*Statements with [n] citations come from the retrieved papers. "
             "Text marked [AI interpretation] is the agents' own inference.*"]
    parts += [f"## {name}\n\n{sections[name]}" for name in order]
    parts.append("## References\n\n" + format_references_markdown(papers))
    return "\n\n".join(parts) + "\n", issues
