"""Command line: ``vectorless-rag index|outline|ask``."""

from __future__ import annotations

import argparse
import json

from .llm import ClaudeLLM
from .pipeline import VectorlessRAG
from .tree import outline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vectorless-rag", description="Vectorless, reasoning-based RAG.")
    parser.add_argument("--model", help="Claude model id (default: claude-opus-5-5)")
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="build a tree index from a Markdown or text file")
    index.add_argument("file")
    index.add_argument("-o", "--output", default="tree.json")
    index.add_argument("--summaries", action="store_true", help="add Claude section summaries")
    show = sub.add_parser("outline", help="print the table of contents")
    show.add_argument("tree")
    ask = sub.add_parser("ask", help="answer a question from the tree")
    ask.add_argument("tree")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print the answer, sections and reasoning as JSON")
    args = parser.parse_args(argv)
    llm = ClaudeLLM(args.model) if args.model else None

    if args.command == "index":
        rag = VectorlessRAG(llm)
        root = rag.index_file(args.file, summaries=args.summaries)
        rag.save(args.output)
        print(f"indexed {sum(1 for _ in root.walk()) - 1} sections -> {args.output}")
        return 0
    rag = VectorlessRAG.load(args.tree, llm)
    if args.command == "outline":
        print(outline(rag.tree))
        return 0
    answer = rag.ask(args.question)
    if args.json:
        sections = [{"node_id": n.node_id, "title": n.title, "lines": [n.start_line, n.end_line]} for n in answer.nodes]
        print(json.dumps({"answer": answer.text, "sections": sections, "reasoning": answer.reasoning}, indent=2))
        return 0
    print(answer.text)
    print("\nSections: " + ", ".join(f"{n.node_id} {n.title}" for n in answer.nodes))
    if answer.reasoning:
        print(f"Why: {answer.reasoning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
