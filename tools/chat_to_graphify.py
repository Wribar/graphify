#!/usr/bin/env python3
"""chat_to_graphify — turn a Claude chat export into a graphify knowledge graph.

Reads a claude.ai ``conversations.json`` export (or one or more Claude Code
``.jsonl`` session files, or a directory of either) and writes a graphify-schema
``graph.json`` you can finish with graphify's own engine::

    python tools/chat_to_graphify.py ~/Downloads/conversations.json -o chats-out
    graphify cluster-only chats-out --no-label      # -> chats-out/graphify-out/graph.html

The graph is tripartite and every edge carries graphify's confidence tag:

    Chat  --about-->    Topic       (EXTRACTED: classifier matched explicit terms)
    Chat  --mentions--> Concept     (EXTRACTED: the term literally appears in the chat)
    Concept --co_occurs--> Concept  (INFERRED: the two share multiple chats)
    Topic --relates--> Topic        (INFERRED: shared concepts)

Nothing leaves your machine — pure stdlib, no network, no LLM.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# --- topic taxonomy: (regex, label). First match wins. -----------------------
CANON = [
    (r"\breact|jsx|component|hook|usestate|useeffect|tailwind|next\.?js\b", "React / Frontend"),
    (r"\bpython|pandas|numpy|django|flask|pytest|asyncio\b", "Python"),
    (r"\bsql|postgres|database|schema|migration|mongo|redis|index\b", "Databases"),
    (r"\bapi|endpoint|rest|graphql|webhook|http\b", "APIs"),
    (r"\bbug|error|fix|debug|crash|traceback|exception|failing|cors\b", "Debugging"),
    (r"\bwrite|essay|blog|draft|edit|copy|email|letter|story|poem\b", "Writing"),
    (r"\bdeploy|docker|kubernetes|aws|cloud|ci|pipeline|nginx|github actions\b", "DevOps"),
    (r"\btest|jest|vitest|coverage|unit|integration\b", "Testing"),
    (r"\bplan|idea|brainstorm|strategy|prioriti|roadmap|decide\b", "Planning"),
    (r"\bml|model|neural|training|llm|prompt|embedding|dataset|rag|fine.?tune\b", "ML / AI"),
    (r"\bmath|equation|calculus|algebra|probability|statistics|bayes\b", "Math"),
    (r"\bgit|commit|branch|merge|rebase|pull request\b", "Git"),
    (r"\btypescript|javascript|node|npm|debounce|function|generic\b", "JS / TS"),
]

STOP = set(
    "the a an and or but of to in for on with at by from is are was were be been being this "
    "that these those it its as i you we they he she my your our their me us them do does did "
    "done have has had will would can could should may might must not no yes if then else when "
    "what how why who which where com www http https org new using like just some any get got "
    "help please need want make made use used file files code how-to about into out up down over "
    "here there thing things way ways lets let also more most very much many really good great "
    "one two three first next last also thanks thank ok okay sure yeah yep".split()
)

# Words that are only capitalized because they start a sentence — reject them as
# proper-noun concept candidates so "Write me an essay" doesn't mint a "Write" node.
COMMON_CAP = set(
    "write edit help make made design should would could getting here there using use used "
    "follow follow-up how what can cant fix parse undo explain draft plan set get add remove "
    "build create update delete run test show tell give want need let lets please thanks when "
    "where why who which this that these those with from into about over under after before "
    "some many much more most best good great also then than they them their your our will "
    "have has had does did done being been what's here's let's i'm i've you're we're".split()
)

# code-ish identifiers, dotted paths, CamelCase, and known proper nouns
RE_IDENT = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b")   # np.array, graph.html
RE_CAMEL = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b")                      # useState, FastAPI
RE_PROPER = re.compile(r"\b([A-Z][a-zA-Z0-9+#.-]{2,})\b")                              # Claude, GitHub, Docker


def _slug(s: str, prefix: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60] or "x"
    return f"{prefix}_{base}"


def _text_of(m: dict) -> str:
    if isinstance(m.get("text"), str) and m["text"].strip():
        return m["text"]
    c = m.get("content")
    if isinstance(c, list):
        parts = []
        for p in c:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
        return " ".join(parts)
    if isinstance(c, str):
        return c
    return ""


def _sender(m: dict) -> str:
    s = str(m.get("sender") or m.get("role") or "").lower()
    return "human" if s in ("human", "user") else "assistant"


# --- loaders -----------------------------------------------------------------
def load_conversations_json(data) -> list[dict]:
    arr = data if isinstance(data, list) else data.get("conversations", [])
    out = []
    for c in arr:
        msgs = [
            {"sender": _sender(m), "text": _text_of(m)}
            for m in (c.get("chat_messages") or c.get("messages") or [])
        ]
        msgs = [m for m in msgs if m["text"]]
        title = (c.get("name") or c.get("title") or "").strip()
        if not title and msgs:
            title = next((m["text"] for m in msgs if m["sender"] == "human"), "")[:64].strip()
        out.append({
            "id": c.get("uuid") or c.get("id") or _slug(title, "c"),
            "title": title or "Untitled conversation",
            "created": c.get("created_at"),
            "messages": msgs,
        })
    return out


def load_jsonl(path: Path) -> list[dict]:
    msgs, created = [], None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        msg = o.get("message") if isinstance(o.get("message"), dict) else (o if o.get("type") in ("user", "assistant") else None)
        role = o.get("type") if o.get("type") in ("user", "assistant") else (msg or {}).get("role")
        if role not in ("user", "assistant") or not msg:
            continue
        t = _text_of(msg)
        if not t:
            continue
        created = created or o.get("timestamp")
        msgs.append({"sender": _sender({"role": role}), "text": t})
    if not msgs:
        return []
    title = next((m["text"] for m in msgs if m["sender"] == "human"), path.stem)[:64].strip()
    return [{"id": _slug(path.stem, "c"), "title": title or path.stem, "created": created, "messages": msgs}]


def gather(paths: list[Path]) -> list[dict]:
    convos = []
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files += sorted(p.rglob("*.json")) + sorted(p.rglob("*.jsonl"))
        else:
            files.append(p)
    for f in files:
        try:
            if f.suffix == ".jsonl":
                convos += load_jsonl(f)
            else:
                convos += load_conversations_json(json.loads(f.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"  ! skipped {f.name}: {e}", file=sys.stderr)
    return [c for c in convos if c["messages"]]


# --- extraction --------------------------------------------------------------
def concepts_of(text: str) -> Counter:
    found = Counter()
    for rx in (RE_IDENT, RE_CAMEL):
        for m in rx.findall(text):
            found[m] += 1
    for m in RE_PROPER.findall(text):
        low = m.lower()
        # skip stopwords, ALLCAPS shouting, and words capitalized only by position
        if low not in STOP and low not in COMMON_CAP and not m.isupper():
            found[m] += 1
    return found


def topic_of(text: str, top_concept: str | None) -> str:
    for rx, label in CANON:
        if re.search(rx, text, re.I):
            return label
    return top_concept.title() if top_concept else "General"


def build_graph(convos: list[dict], max_concepts: int, min_chats: int, source_name: str) -> dict:
    # per-chat concept counts + corpus document frequency
    chat_concepts: dict[str, Counter] = {}
    doc_freq: Counter = Counter()
    for c in convos:
        blob = c["title"] + "\n" + "\n".join(m["text"] for m in c["messages"][:40])
        cc = concepts_of(blob)
        chat_concepts[c["id"]] = cc
        for term in cc:
            doc_freq[term] += 1

    # keep concepts that appear in >= min_chats (cross-chat structure) — else the
    # most frequent, capped. single-chat corpora fall back to top terms.
    ranked = sorted(doc_freq.items(), key=lambda kv: (kv[1], sum(chat_concepts[c["id"]][kv[0]] for c in convos)), reverse=True)
    kept = [t for t, df in ranked if df >= min_chats]
    if len(kept) < 8:  # thin corpus: relax so a single session still yields a graph
        kept = [t for t, _ in ranked]
    kept = kept[:max_concepts]
    keep_set = set(kept)

    nodes: list[dict] = []
    links: list[dict] = []
    seen = set()

    def add_node(nid, label, ftype, loc):
        if nid in seen:
            return
        seen.add(nid)
        nodes.append({
            "label": label, "file_type": ftype,
            "source_file": source_name, "source_location": loc,
            "norm_label": label.lower(), "id": nid,
        })

    topic_ids: dict[str, str] = {}
    concept_chats: dict[str, set] = defaultdict(set)

    for c in convos:
        cid = "chat_" + re.sub(r"[^a-z0-9]+", "_", c["id"].lower()).strip("_")[:48]
        cc = chat_concepts[c["id"]]
        top_concept = next((t for t, _ in cc.most_common() if t in keep_set), None)
        topic = topic_of(c["title"] + " " + " ".join(m["text"] for m in c["messages"][:4]), top_concept)
        add_node(cid, f"Chat: {c['title'][:70]}", "chat", c.get("created") or "chat")

        if topic not in topic_ids:
            tid = _slug(topic, "topic")
            topic_ids[topic] = tid
            add_node(tid, topic, "topic", "topic")
        links.append({
            "relation": "about", "confidence": "EXTRACTED", "weight": 1.0, "confidence_score": 1.0,
            "source_file": source_name, "source_location": "classifier",
            "source": cid, "target": topic_ids[topic],
        })

        for term, n in cc.items():
            if term not in keep_set:
                continue
            kid = _slug(term, "concept")
            add_node(kid, term, "concept", "mention")
            links.append({
                "relation": "mentions", "confidence": "EXTRACTED",
                "weight": float(min(3, n)), "confidence_score": 1.0,
                "source_file": source_name, "source_location": f"x{n}",
                "source": cid, "target": kid,
            })
            concept_chats[term].add(c["id"])

    # INFERRED concept co-occurrence (share >= 2 chats) -> the connective tissue
    kept_list = [t for t in kept if len(concept_chats[t]) >= 1]
    for i in range(len(kept_list)):
        for j in range(i + 1, len(kept_list)):
            a, b = kept_list[i], kept_list[j]
            shared = concept_chats[a] & concept_chats[b]
            if len(shared) >= 2:
                links.append({
                    "relation": "co_occurs", "confidence": "INFERRED",
                    "weight": float(len(shared)), "confidence_score": round(min(0.9, 0.3 + 0.15 * len(shared)), 2),
                    "source_file": source_name, "source_location": f"{len(shared)}_chats",
                    "source": _slug(a, "concept"), "target": _slug(b, "concept"),
                })

    return {
        "directed": False, "multigraph": False, "graph": {}, "hyperedges": [],
        "nodes": nodes, "links": links,
    }


def main():
    ap = argparse.ArgumentParser(description="Convert a Claude chat export into a graphify graph.json")
    ap.add_argument("inputs", nargs="+", help="conversations.json, .jsonl file(s), or a directory")
    ap.add_argument("-o", "--out", default="chats-out", help="output dir (graph.json goes in <out>/graphify-out/)")
    ap.add_argument("--max-concepts", type=int, default=180, help="cap on concept nodes (default 180)")
    ap.add_argument("--min-chats", type=int, default=2, help="min chats a concept must span to be kept (default 2)")
    args = ap.parse_args()

    convos = gather([Path(p).expanduser() for p in args.inputs])
    if not convos:
        print("No conversations found. Expected claude.ai conversations.json or Claude Code .jsonl.", file=sys.stderr)
        sys.exit(1)

    source_name = "conversations.json"
    graph = build_graph(convos, args.max_concepts, args.min_chats, source_name)

    out_dir = Path(args.out) / "graphify-out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "graph.json").write_text(json.dumps(graph, indent=1), encoding="utf-8")

    n_chat = sum(1 for n in graph["nodes"] if n["file_type"] == "chat")
    n_topic = sum(1 for n in graph["nodes"] if n["file_type"] == "topic")
    n_concept = sum(1 for n in graph["nodes"] if n["file_type"] == "concept")
    print(f"Parsed {len(convos)} conversations -> {out_dir/'graph.json'}")
    print(f"  {n_chat} chats · {n_topic} topics · {n_concept} concepts · {len(graph['links'])} edges")
    print(f"\nFinish with graphify's engine:\n  graphify cluster-only {args.out} --no-label")


if __name__ == "__main__":
    main()
