"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    q_canon = canon(question)
    candidates = [
        (n, canon(d.get("label", "")))
        for n, d in g.nodes(data=True)
        if d.get("type") not in ("Page", "Section", "Object")
    ]
    candidates.sort(key=lambda item: (-len(item[1]), item[0]))
    out: list[str] = []
    seen: set[str] = set()
    for n, lbl in candidates:
        if not lbl:
            continue
        if " " not in lbl and "." not in lbl and len(lbl) < 4:
            continue
        if re.search(r"(?<![a-z0-9.])" + re.escape(lbl) + r"(?![a-z0-9.])", q_canon):
            if n not in seen:
                seen.add(n)
                out.append(n)
    added_pages = 0
    for c in get_retriever().search(question, k_pages * 4):
        pnode = f"page:{c['slug']}"
        if pnode in g and pnode not in seen:
            seen.add(pnode)
            out.append(pnode)
            added_pages += 1
            if added_pages >= k_pages:
                break
    return out


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    start_set = {n for n in start if n in g}
    visited = set(start_set)
    edges_seen: set[tuple[str, str, int | str]] = set()
    kept_edges: list[tuple] = []
    q = deque((n, 0) for n in start if n in g)
    while q:
        node, dist = q.popleft()
        if dist >= hops:
            continue
        if node not in start_set and g.degree(node) > HUB_DEGREE:
            continue
        inc = list(g.out_edges(node, keys=True, data=True)) + list(g.in_edges(node, keys=True, data=True))
        for u, v, k, d in inc:
            if d.get("relation") in SKIP_RELATIONS:
                continue
            ekey = (u, v, k)
            if ekey not in edges_seen:
                edges_seen.add(ekey)
                kept_edges.append((u, v, d))
            nbr = v if u == node else u
            if nbr not in visited:
                visited.add(nbr)
                q.append((nbr, dist + 1))
    return visited, kept_edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    q_toks = set(tokenize(question))
    cand_edges = [
        (u, v, d) for u, v, d in edges
        if d.get("layer") == "llm" or d.get("relation") in {"RELATED", "LINKS_TO", "MENTIONS"}
    ]
    cand_edges.sort(
        key=lambda e: (
            _edge_score(e[2], q_toks, g, e[0], e[1]),
            1 if e[2].get("layer") == "llm" else 0,
            e[2].get("weight", 0),
        ),
        reverse=True,
    )
    fact_lines: list[str] = []
    seen_lines: set[str] = set()
    kept_facts: list[tuple] = []
    for u, v, d in cand_edges:
        src = d.get("source", "")
        line = f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}   [{src}]"
        if d.get("layer") == "llm" and d.get("evidence"):
            line += f' "{d["evidence"]}"'
        if line in seen_lines:
            continue
        seen_lines.add(line)
        fact_lines.append(line)
        kept_facts.append((u, v, d))
        if len(fact_lines) >= MAX_FACTS:
            break

    reached_pages = {n[5:]: n for n in nodes if n.startswith("page:")}
    page_scores: dict[str, float] = {slug: 0.0 for slug in reached_pages}
    for u, v, d in kept_facts:
        is_llm = d.get("layer") == "llm"
        w_edge = 3.0 if is_llm else 1.0
        for end in (u, v):
            if end.startswith("page:"):
                slug = end[5:]
                if slug in page_scores:
                    page_scores[slug] += w_edge
        src = d.get("source", "")
        if src in page_scores:
            page_scores[src] += 4.0 if is_llm else 1.5
    for slug, pnode in reached_pages.items():
        lbl_toks = set(tokenize(g.nodes[pnode].get("label", "") + " " + slug.replace("-", " ")))
        page_scores[slug] += 0.25 * len(q_toks & lbl_toks)

    top_pages = sorted(reached_pages, key=lambda s: (-page_scores[s], s))[:MAX_PAGES]
    ret = get_retriever()
    chunk_scores = ret.bm25.scores(tokenize(question))
    best_chunk_by_slug: dict[str, tuple[float, dict]] = {}
    top_set = set(top_pages)
    for idx, ch in enumerate(ret.chunks):
        slug = ch["slug"]
        if slug not in top_set:
            continue
        sc = chunk_scores[idx]
        if slug not in best_chunk_by_slug or sc > best_chunk_by_slug[slug][0]:
            best_chunk_by_slug[slug] = (sc, ch)

    passages = [
        f"[{slug}] {best_chunk_by_slug[slug][1]['text']}"
        for slug in top_pages if slug in best_chunk_by_slug
    ]
    sections: list[str] = []
    if fact_lines:
        sections.append("Graph facts:\n" + "\n".join(fact_lines))
    if passages:
        sections.append("Passages:\n" + "\n\n".join(passages))
    context = "\n\n".join(sections)
    return context, [s for s in top_pages if s in best_chunk_by_slug] or top_pages


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
