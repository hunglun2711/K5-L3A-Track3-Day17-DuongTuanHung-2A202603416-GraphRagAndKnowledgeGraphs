"""Bonus — GraphRAG Global Search via Louvain community summaries (Edge et al., 2024).

    python -m kb.global_rag --build
    python -m kb.global_rag --eval-aggregation
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import networkx as nx

from . import config, llm
from .flat_rag import generate
from .graph_build import load as load_graph

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}
SUMMARIES_FILE = config.OUT / "community_summaries.json"
GLOBAL_COST_FILE = config.OUT / "global_costs.json"

SUMMARY_SYSTEM = """You summarize one thematic community from a software SDK knowledge graph.
Using ONLY the provided facts and pages, write a concise factual summary (at most 180 words).
Keep exact API names, method signatures, defaults, limitations, and language/feature lists.
Cite source page slugs in square brackets [slug] after each claim."""

MAP_SYSTEM = """You are the MAP stage of GraphRAG Global Search.
Given a question and one community summary, reply with one JSON object and nothing else:
{"score": <integer 0-10>, "points": "<relevant facts with [slug] citations, or empty if score=0>"}
Score 0 if the community has nothing relevant to the question."""


def _undirected_projection(g: nx.MultiDiGraph) -> nx.Graph:
    ug = nx.Graph()
    for n, d in g.nodes(data=True):
        if d.get("type") not in ("Section", "Object"):
            ug.add_node(n, **d)
    for u, v, d in g.edges(data=True):
        if d.get("relation") in SKIP_RELATIONS or u == v:
            continue
        if u not in ug or v not in ug:
            continue
        w = 2.0 if d.get("layer") == "llm" else 1.0
        if ug.has_edge(u, v):
            ug[u][v]["weight"] += w
        else:
            ug.add_edge(u, v, weight=w)
    return ug


def _community_context(g: nx.MultiDiGraph, members: set[str]) -> tuple[str, list[str]]:
    pages = sorted({n[5:] for n in members if n.startswith("page:")})
    entities = [
        f"{g.nodes[n].get('label', n)} ({g.nodes[n].get('type', '')})"
        for n in sorted(members) if not n.startswith("page:")
    ]
    llm_facts, other_facts = [], []
    for u, v, d in g.edges(data=True):
        if u not in members or v not in members:
            continue
        rel = d.get("relation", "")
        if rel in SKIP_RELATIONS:
            continue
        lu = g.nodes[u].get("label", u)
        lv = g.nodes[v].get("label", v)
        src = d.get("source", "")
        if d.get("layer") == "llm":
            ev = d.get("evidence", "")
            llm_facts.append(f"- {lu} -[{rel}]-> {lv} [{src}] \"{ev}\"")
        elif rel in ("MENTIONS", "LINKS_TO"):
            other_facts.append(f"- {lu} -[{rel}]-> {lv} [{src}]")
    lines = [
        f"Pages ({len(pages)}): {', '.join(pages[:25])}",
        f"Key entities ({len(entities)}): {', '.join(entities[:35])}",
        "Semantic facts:",
        *(llm_facts[:45] or other_facts[:25] or ["(none)"]),
    ]
    return "\n".join(lines), pages


def build_communities(seed: int = 42, force: bool = False) -> tuple[list[dict], dict]:
    """Detect Louvain communities and summarize each non-trivial community."""
    if SUMMARIES_FILE.exists() and not force:
        summaries = json.loads(SUMMARIES_FILE.read_text(encoding="utf-8"))
        stats = json.loads(GLOBAL_COST_FILE.read_text(encoding="utf-8")) if GLOBAL_COST_FILE.exists() else {}
        return summaries, stats

    g = load_graph()
    ug = _undirected_projection(g)
    comms = sorted(
        (c for c in nx.community.louvain_communities(ug, weight="weight", seed=seed) if len(c) >= 3),
        key=len,
        reverse=True,
    )
    jobs = []
    for idx, members in enumerate(comms):
        ctx, pages = _community_context(g, members)
        jobs.append((idx, len(members), pages, ctx))

    llm.reset_usage()

    def _summarize(job: tuple[int, int, list[str], str]) -> dict:
        idx, size, pages, ctx = job
        text = llm.chat(ctx, system=SUMMARY_SYSTEM, tier="fast", max_tokens=500).strip()
        return {"id": f"c{idx:02d}", "size": size, "pages": pages, "summary": text}

    summaries = llm.pmap(_summarize, jobs)
    u = llm.reset_usage()
    SUMMARIES_FILE.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    stats = {
        "communities": len(summaries),
        "calls": u.calls,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "llm_seconds": round(u.seconds, 1),
        "cost_usd": round(u.cost_usd(), 4),
    }
    GLOBAL_COST_FILE.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return summaries, stats


def answer(question: str, max_communities: int = 6) -> dict:
    """Global Search map-reduce over community summaries."""
    summaries, _ = build_communities()

    def _map_one(comm: dict) -> dict:
        prompt = f"Question: {question}\n\nCommunity {comm['id']} (pages: {', '.join(comm['pages'][:15])}):\n{comm['summary']}"
        raw = llm.chat(prompt, system=MAP_SYSTEM, tier="fast", max_tokens=400)
        data = llm.parse_json(raw, default={})
        if not isinstance(data, dict):
            data = {}
        try:
            score = int(data.get("score", 0))
        except (TypeError, ValueError):
            score = 0
        return {
            "id": comm["id"],
            "score": score,
            "points": str(data.get("points") or "").strip(),
            "pages": comm["pages"],
        }

    mapped = llm.pmap(_map_one, summaries)
    relevant = [m for m in mapped if m["score"] > 0 and m["points"]]
    relevant.sort(key=lambda m: -m["score"])
    selected = relevant[:max_communities]
    context = "\n\n".join(f"[{m['id']}, score={m['score']}] {m['points']}" for m in selected)
    cited = re.findall(r"\[([a-z0-9][a-z0-9-]*)\]", context)
    known = {p for c in summaries for p in c["pages"]}
    pages = list(dict.fromkeys(s for s in cited if s in known))
    if not pages:
        pages = list(dict.fromkeys(p for m in selected for p in m["pages"]))[:6]
    ans = generate(question, context or "No relevant community summaries found.")
    return {
        "answer": ans,
        "pages": pages,
        "communities_used": len(selected),
        "context_tokens": llm.approx_tokens(context),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval-aggregation", action="store_true")
    args = ap.parse_args()
    if args.build:
        _, stats = build_communities(force=True)
        print(json.dumps(stats, indent=2))
    if args.eval_aggregation:
        from . import benchmark
        build_communities()
        qs = [q for q in benchmark.load_questions() if q["type"] == "aggregation"]
        for q in qs:
            llm.reset_usage()
            out = answer(q["question"])
            u = llm.reset_usage()
            verdict = benchmark.judge(q, out["answer"])
            rec = benchmark.page_recall(out["pages"], q["gold_pages"])
            print(json.dumps({
                "id": q["id"],
                "score": verdict["score"],
                "reason": verdict["reason"],
                "recall": rec,
                "calls": u.calls,
                "tokens_in": u.input_tokens,
                "tokens_out": u.output_tokens,
                "cost_usd": round(u.cost_usd(), 5),
                "answer": out["answer"],
            }, ensure_ascii=False, indent=2))
