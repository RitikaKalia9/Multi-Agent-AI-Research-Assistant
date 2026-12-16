"""ML Research Discovery: hybrid ranking + K-Means over freshly searched papers.

Every paper gets two similarity scores against the topic:
  * lexical  - TF-IDF cosine similarity (shared words), best of topic and topic + expansion
  * semantic - Sentence-Transformer embedding cosine similarity (shared meaning)
A configurable fusion (weighted sum or reciprocal-rank fusion) combines them into the
hybrid score used for ordering. A paper is dropped or flagged only when BOTH signals are
weak, so relevant papers that use different terminology are kept.

Papers come from arXiv and the web on every run. Nothing is stored on disk:
the analysis lives in memory and is discarded when the run ends.
"""

from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

from config import settings
from services import semantic
from services.query_expansion import derive_facets

_AUTO = object()  # "use the shared Sentence-Transformer model"
MAX_CLUSTERS = 6
MIN_TO_CLUSTER = 4

# Words that appear in most abstracts and therefore make useless theme names
_GENERIC = {
    "abstract", "analysis", "approach", "approaches", "based", "data", "method", "methods",
    "model", "models", "new", "novel", "paper", "performance", "propose", "proposed",
    "research", "results", "show", "shows", "study", "system", "systems", "use", "used",
    "using", "work", "application", "applications", "review",
}
_ACRONYMS = {"ai", "ml", "nlp", "cnn", "rnn", "llm", "llms", "rag", "gan", "iot", "mri",
             "ct", "ecg", "eeg", "gpt", "bert", "dna", "rna", "ehr", "xai"}


def _theme_name(terms, weights, limit=3):
    """Up to `limit` distinct phrases, readable as e.g. 'Medical Imaging / CNN'."""
    chosen, used = [], set()
    ordered = sorted((i for i in range(len(terms)) if weights[i] > 0), key=lambda i: -weights[i])
    for i in ordered:
        words = terms[i].split()
        stems = {w.rstrip("s") for w in words}
        if stems & used or any(w in _GENERIC or w.isdigit() or len(w) < 2 for w in words):
            continue
        chosen.append(" ".join(w.upper() if w in _ACRONYMS else w.capitalize() for w in words))
        used |= stems
        if len(chosen) == limit:
            break
    return " / ".join(chosen)


def _cluster(X):
    """Pick k by silhouette score. Returns (labels, score); one cluster if nothing is sensible."""
    n = X.shape[0]
    labels, best = [0] * n, None
    if n < MIN_TO_CLUSTER:
        return labels, best
    # Cap k so groups average at least ~4 papers. Taking the best silhouette over many k on a few
    # papers rewards splitting noise into pairs, which would make weak structure look strong.
    for k in range(2, min(MAX_CLUSTERS, max(2, n // 4), n // 2) + 1):
        found = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
        sizes = Counter(found)
        if len(sizes) < 2 or min(sizes.values()) < 2:  # no one-paper "themes"
            continue
        quality = silhouette_score(X, found, metric="cosine")
        if best is None or quality > best:
            labels, best = list(found), float(quality)
    return labels, best


def _null_silhouette(X, runs):
    """95th percentile of the best silhouette that structureless data of the same shape reaches.

    Silhouette is biased upwards for few points in many dimensions (noise alone can score 0.3),
    so a score only counts as real structure if it beats this. The null keeps every feature's
    values but shuffles them across papers, which destroys any grouping between papers.
    """
    dense = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    if runs <= 0 or dense.size > 4_000_000:
        return None
    rng = np.random.default_rng(0)
    scores = []
    for _ in range(runs):
        shuffled = np.column_stack([rng.permutation(col) for col in dense.T])
        _, score = _cluster(shuffled)
        if score is not None:
            scores.append(score)
    return float(np.percentile(scores, 95)) if scores else None


def _competition_ranks(scores):
    """1 = best. Equal scores share a rank."""
    return [1 + sum(other > score for other in scores) for score in scores]


def fuse(lexical, semantic_scores, method=None, weight=None):
    """Combine the two signals into one hybrid score per paper.

    weighted: w * min(1, lexical / LEXICAL_SATURATION) + (1 - w) * semantic
              TF-IDF cosines are small (0.1 is already a good match) while embedding
              cosines are larger, so the lexical score is rescaled before mixing.
    rrf:      weighted reciprocal-rank fusion, scaled so rank 1 on both lists = 1.0.
              It ignores score magnitudes, so the numbers only compare papers in one run.
    Without semantic scores the hybrid score is the plain TF-IDF cosine.
    """
    if semantic_scores is None:
        return [float(x) for x in lexical]
    method = method or settings.RANKING_METHOD
    w = settings.LEXICAL_WEIGHT if weight is None else min(1.0, max(0.0, weight))
    if method == "rrf":
        k = settings.RRF_K
        lex_rank, sem_rank = _competition_ranks(list(lexical)), _competition_ranks(list(semantic_scores))
        return [(w * (1 / (k + lex_rank[i]) if lexical[i] > 0 else 0.0)
                 + (1 - w) * (1 / (k + sem_rank[i]) if semantic_scores[i] > 0 else 0.0))
                * (k + 1) for i in range(len(lexical))]
    sat = max(settings.LEXICAL_SATURATION, 1e-9)
    return [w * min(1.0, float(lexical[i]) / sat) + (1 - w) * float(semantic_scores[i])
            for i in range(len(lexical))]


def _facet_vectors(encoder, facets, terms):
    """One unit vector per topic part, widened with the related terms that belong to it.

    A bare phrase such as "health care" sits closest to papers that use those exact words
    (mental-health care) and far from relevant ones about medical imaging or EHRs. Each
    expansion term is therefore attached to the part it is most similar to, and the part's
    vector is blended with its terms, so "health care" also stands for what the literature
    calls clinical, imaging, EHR and so on.
    """
    parts = semantic.unit_rows(encoder.encode(list(facets)))
    if not len(terms) or settings.FACET_TERM_WEIGHT <= 0:
        return parts
    term_vecs = semantic.unit_rows(encoder.encode(list(terms)))
    owner = (term_vecs @ parts.T).argmax(axis=1)
    out = parts.copy()
    for f in range(len(facets)):
        mine = term_vecs[owner == f]
        if len(mine):
            out[f] = (1 - settings.FACET_TERM_WEIGHT) * parts[f] + settings.FACET_TERM_WEIGHT * mine.mean(axis=0)
    return semantic.unit_rows(out)


def _semantic_scores(query, terms, texts, encoder, info, facets=()):
    """Return (scores, unit vectors, per-facet scores) or (None, None, None) if unavailable.

    With two or more topic parts ("facets", e.g. "transformer self-attention" and
    "healthcare") the score is the paper's WEAKEST match across the parts, so a paper
    about only one part cannot rank high. Otherwise the topic vector is blended with the
    expansion terms.
    """
    auto = encoder is _AUTO
    encoder = semantic.get_encoder() if auto else encoder
    if encoder is None:
        if not auto or settings.SEMANTIC_ENABLED:
            info["warnings"].append("Semantic ranking unavailable ("
                                    + (semantic.unavailable_reason() if auto else "no encoder")
                                    + "); ranked with TF-IDF only")
        return None, None, None
    try:
        docs = semantic.unit_rows(encoder.encode(texts))
        if len(facets) >= 2:
            per_facet = np.clip(docs @ _facet_vectors(encoder, facets, terms).T, 0.0, 1.0)
            scores, info["facets"] = per_facet.min(axis=1), list(facets)
        else:
            query_vec = semantic.query_vector(encoder.encode([query] + list(terms)),
                                              settings.EXPANSION_ORIGINAL_WEIGHT)
            per_facet, scores = None, np.clip(docs @ query_vec, 0.0, 1.0)
    except Exception as e:  # noqa: BLE001 - never lose the run over the embedding step
        info["warnings"].append(f"Semantic ranking failed ({type(e).__name__}); ranked with TF-IDF only")
        return None, None, None
    info["semantic"] = True
    info["model"] = getattr(encoder, "model_name", type(encoder).__name__)
    return scores, docs, per_facet


def analyse(query, papers, expansion=None, encoder=_AUTO, limit=None):
    """Return (kept papers ordered by relevance, themes, info).

    `expansion` (optional) adds LLM-suggested related terms. `encoder` is anything with
    encode(list[str]) -> unit vectors; by default the shared Sentence-Transformer.
    `limit` keeps only the best N after ranking.
    """
    info = {"silhouette": None, "dropped": 0, "duplicates": 0, "trimmed": 0, "warnings": [],
            "semantic": False, "method": None, "model": None, "facets": [],
            "excluded": [], "cluster_quality": "none"}
    if not papers:
        return [], [], info
    stop_words = list(ENGLISH_STOP_WORDS)
    vectorizer = TfidfVectorizer(stop_words=stop_words, ngram_range=(1, 2), sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform(f"{p.title}. {p.abstract}" for p in papers)
    except ValueError:  # no usable words
        info["warnings"].append("The papers contain no usable text for ranking")
        return list(papers), [], info

    terms = list(expansion.terms) if expansion is not None else []
    lexical = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    if terms:  # expansion can only help: a paper keeps its plain-topic score if that is higher
        expanded = cosine_similarity(vectorizer.transform([f"{query} {' '.join(terms)}"]), matrix)[0]
        lexical = np.maximum(lexical, expanded)

    texts = [semantic.paper_text(p.title, p.abstract) for p in papers]
    facets = list(expansion.facets) if expansion is not None else []
    if len(facets) < 2 and settings.DERIVE_FACETS:  # the LLM gave no topic parts: split the topic itself so the gate still works
        facets = derive_facets(query)
    sem, doc_vectors, per_facet = _semantic_scores(query, terms, texts, encoder, info, facets)
    hybrid = fuse(lexical, sem)
    info["method"] = settings.RANKING_METHOD if sem is not None else "tfidf"

    def supported(i):  # unrelated only if BOTH signals are below their floors
        return lexical[i] >= settings.MIN_RELEVANCE or (sem is not None and sem[i] >= settings.MIN_SEMANTIC)

    pool_median = float(np.median(sem)) if sem is not None and info["facets"] else 0.0

    def weak(i):  # low relevance only if BOTH signals are weak ...
        if sem is None:
            return lexical[i] < settings.LOW_RELEVANCE
        if info["facets"]:  # ... except with topic parts: missing a part is enough, words cannot excuse it.
            # Also weak when far below the rest of the pool, however high the absolute score is.
            return sem[i] < max(settings.LOW_FACET_SEMANTIC, settings.FACET_RELATIVE * pool_median)
        return lexical[i] < settings.LOW_RELEVANCE and sem[i] < settings.LOW_SEMANTIC

    # Clearly relevant papers first, weak ones last; best hybrid score first within each
    order = sorted(range(len(papers)), key=lambda i: (weak(i), -hybrid[i]))  # stable: ties keep search order

    # Drop clearly unrelated papers, but never leave the agents with almost nothing
    keep = [i for i in order if supported(i)]
    if len(keep) < settings.MIN_RELEVANT_PAPERS:
        keep = order[: settings.MIN_RELEVANT_PAPERS]
    info["dropped"] = len(order) - len(keep)

    if doc_vectors is not None:  # the same paper under two titles: keep the better-ranked copy
        accepted = []
        for i in keep:
            if any(float(doc_vectors[i] @ doc_vectors[j]) >= settings.DUPLICATE_SIMILARITY for j in accepted):
                info["duplicates"] += 1
            else:
                accepted.append(i)
        keep = accepted

    if settings.EXCLUDE_LOW_RELEVANCE:  # off-topic papers leave the analysis, if enough remain
        weak_keep = sorted((i for i in keep if weak(i)), key=lambda i: hybrid[i])  # worst first
        # Never remove more than a share of the candidates: a gate that removes most of the pool is
        # measuring the topic wording, not relevance. Whatever is spared stays, flagged, ranked last.
        room = int(settings.EXCLUDE_MAX_SHARE * len(keep))
        out = set(weak_keep[:room])
        if len(keep) - len(out) >= settings.MIN_RELEVANT_PAPERS and out:
            info["excluded"] = [{"title": papers[i].title, "source": papers[i].source,
                                 "url": papers[i].abs_url,
                                 "facet_scores": None if per_facet is None
                                 else [round(float(x), 3) for x in per_facet[i]]}
                                for i in weak_keep[:room]]
            keep = [i for i in keep if i not in out]

    if limit and len(keep) > limit:
        info["trimmed"] = len(keep) - limit
        keep = keep[:limit]

    ranked = [papers[i] for i in keep]
    for p, i in zip(ranked, keep):
        p.relevance = round(float(hybrid[i]), 3)
        p.lexical = round(float(lexical[i]), 3)
        p.semantic = None if sem is None else round(float(sem[i]), 3)
        p.facet_scores = None if per_facet is None else [round(float(x), 3) for x in per_facet[i]]
        p.low_relevance = bool(weak(i))

    relevant = [n for n, p in enumerate(ranked) if not p.low_relevance]
    low = len(ranked) - len(relevant)
    if low:
        info["warnings"].append(f"{low} paper(s) have low relevance and are flagged")
    if len(relevant) < settings.MIN_RELEVANT_PAPERS:
        info["warnings"].append("Too few relevant papers; treat conclusions with caution")
    if not relevant:
        return ranked, [], info

    rows_kept = [keep[n] for n in relevant]
    X = matrix[rows_kept]  # TF-IDF rows: used to name the themes
    use_embeddings = settings.CLUSTER_ON_EMBEDDINGS and doc_vectors is not None
    space = doc_vectors[rows_kept] if use_embeddings else X
    labels, silhouette = _cluster(space)
    info["silhouette"] = None if silhouette is None else round(silhouette, 3)
    null = None if silhouette is None else _null_silhouette(space, settings.CLUSTER_NULL_RUNS)
    info["null_silhouette"] = None if null is None else round(null, 3)
    info["cluster_space"] = "embeddings" if use_embeddings else "tfidf"
    if silhouette is None:
        if len(relevant) < MIN_TO_CLUSTER:
            info["warnings"].append("Too few papers to cluster; shown as a single theme")
    elif silhouette < settings.MIN_SILHOUETTE or (null is not None and silhouette <= null):
        info["cluster_quality"] = "weak"
        why = (f"silhouette {info['silhouette']} is below {settings.MIN_SILHOUETTE}"
               if silhouette < settings.MIN_SILHOUETTE else
               f"silhouette {info['silhouette']} does not beat the {info['null_silhouette']} that "
               "structureless data of the same size reaches")
        info["warnings"].append(
            f"Weak clustering ({why}): the papers do not split into well-separated themes, so they "
            "are treated as one broad theme and no thematic claims are made")
        labels = [0] * len(relevant)
    else:
        info["cluster_quality"] = "ok"

    terms_ = vectorizer.get_feature_names_out()
    overall = X.mean(axis=0).A1
    themes = []
    for label in dict.fromkeys(labels):  # most relevant cluster first
        rows = [r for r, value in enumerate(labels) if value == label]
        centre = X[rows].mean(axis=0).A1
        # Prefer terms that set this cluster apart from the others
        weights = centre - overall if len(rows) < len(labels) else centre
        members = [relevant[r] for r in rows]
        name = _theme_name(terms_, weights) or ranked[members[0]].title
        themes.append({
            "name": name,
            "keywords": name.split(" / "),
            "count": len(members),
            "papers": [n + 1 for n in members],  # same numbers as the citations
            "titles": [ranked[n].title for n in members],
            "representative": members[0] + 1,
            "relevance": round(sum(ranked[n].relevance for n in members) / len(members), 3),
            "reliable": info["cluster_quality"] == "ok",
        })
    return ranked, themes, info


def discover(query, search, limit=None, expansion=None, encoder=_AUTO):
    """Search arXiv and the web, then rank and cluster the results in memory.

    `search(query, max_results=...)` returns (papers, warnings). If an `expansion` with
    terms is given, `search` is also called with `expansion=` and may return a larger
    candidate pool; the best `limit` papers are kept after hybrid ranking.
    Returns (papers, warnings, ml_results). Papers are numbered in the returned order.
    """
    limit = settings.clamp_limit(limit)
    use_expansion = expansion is not None and expansion.has_terms
    if use_expansion:
        found, warnings = search(query, max_results=limit, expansion=expansion)
    else:
        found, warnings = search(query, max_results=limit)
    papers, themes, info = analyse(query, found, expansion if use_expansion else None, encoder, limit)
    ranking = {
        "method": info["method"] or "tfidf",
        "semantic": info["semantic"],
        "model": info["model"],
        "lexical_weight": settings.LEXICAL_WEIGHT,
        "saturation": settings.LEXICAL_SATURATION,
        "facets": info["facets"],
    }
    ml = {
        "requested": limit,
        "fetched": len(found),
        "retrieved": len(papers),
        "dropped": info["dropped"],
        "duplicates_removed": info["duplicates"],
        "beyond_limit": info["trimmed"],
        "sources": dict(Counter(p.source for p in found)),  # actual number per source
        "silhouette": info["silhouette"],
        "cluster_quality": info["cluster_quality"],
        "min_silhouette": settings.MIN_SILHOUETTE,
        "null_silhouette": info.get("null_silhouette"),
        "excluded": info["excluded"],
        "ranking": ranking,
        "expansion": expansion.as_dict() if expansion is not None else None,
        "matches": [{"number": n, "title": p.title, "score": p.relevance, "lexical": p.lexical,
                     "semantic": p.semantic, "facet_scores": p.facet_scores, "source": p.source,
                     "url": p.abs_url, "low_relevance": p.low_relevance}
                    for n, p in enumerate(papers, 1)],
        "themes": themes,
    }
    extra = [expansion.warning] if expansion is not None and expansion.warning else []
    return papers, extra + list(warnings) + info["warnings"], ml


def ranking_summary(ml):
    """One plain sentence describing how the papers were ranked (used in prompts and report)."""
    r = ml.get("ranking") or {}
    if not r.get("semantic"):
        return "TF-IDF cosine similarity between the topic and each title and abstract"
    lexical = r.get("lexical_weight", settings.LEXICAL_WEIGHT)
    how = ("reciprocal-rank fusion" if r.get("method") == "rrf"
           else f"weighted sum (lexical {lexical:.2f}, semantic {1 - lexical:.2f})")
    text = (f"hybrid of TF-IDF cosine similarity (lexical) and Sentence-Transformer "
            f"embedding cosine similarity (semantic, model {r.get('model')}), combined by {how}")
    if r.get("facets"):
        text += ("; the semantic score is the weakest match across the topic parts "
                 + ", ".join(f'"{f}"' for f in r["facets"])
                 + ", and a paper is flagged when it hardly covers one of them")
    else:
        text += "; a paper is dropped or flagged only when both its lexical and semantic scores are weak"
    return text


def format_ml_markdown(ml):
    """Compact summary used in agent prompts and in the report."""
    sources = ", ".join(f"{name}: {count}" for name, count in ml["sources"].items())
    lines = [f"Papers analysed: {ml['retrieved']} (fetched {ml['fetched']}"
             + (f"; {sources}" if sources else "") + ")."]
    if ml["matches"]:
        lines.append(f"Ranking: {ranking_summary(ml)}.")
    expansion = ml.get("expansion")
    if expansion and expansion.get("terms"):
        lines.append("Search expansion terms (suggested by the LLM to widen the search; "
                     "not evidence): " + "; ".join(expansion["terms"]) + ".")
    if not ml["matches"]:
        lines.append("No papers were retrieved, so no themes were computed.")
    if ml["silhouette"] is not None:
        lines.append(f"Silhouette score: {ml['silhouette']}.")
    if ml.get("cluster_quality") == "weak":
        lines.append(f"WARNING: the silhouette score is below {ml['min_silhouette']}, so the papers do not "
                     "form well-separated themes. Do not present any grouping as a research finding or "
                     "discovery; treat the papers as one broad theme.")
    if ml.get("excluded"):
        lines.append(f"{len(ml['excluded'])} off-topic paper(s) were excluded before analysis.")
    for i, t in enumerate(ml["themes"], 1):
        refs = "".join(f"[{n}]" for n in t["papers"])
        lines.append(f"- Theme {i}: {t['name']} - {t['count']} paper(s) {refs}; representative "
                     f"[{t['representative']}]; mean similarity {t['relevance']}")
    low = "".join(f"[{m['number']}]" for m in ml["matches"] if m["low_relevance"])
    if low:
        lines.append(f"- Low relevance (not clustered): {low}")
    return "\n".join(lines)
