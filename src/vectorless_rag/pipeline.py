"""Reasoning-based retrieval: Claude reads the outline, picks sections, answers with citations."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .llm import LLM, ClaudeLLM
from .tree import Node, build_tree, from_dict, outline, section_text, to_dict

NAV_SYSTEM = "You navigate document outlines to find the sections that answer a question."
NAV_PROMPT = """Here is the table of contents of a document. Each line is "node_id | title — summary".

<outline>
{outline}
</outline>

Question: {question}

Pick up to {max_nodes} sections most likely to contain the answer, best first.
Reply with only JSON: {{"node_ids": ["0003"], "reasoning": "one sentence"}}"""

SUMMARY_PROMPT = (
    'Summarize the section "{title}" (lines {start}-{end} of the document above) in one sentence '
    "for a table of contents. Reply with the sentence only."
)

ANSWER_SYSTEM = (
    "Answer using only the provided document sections. Cite sections inline as [node_id]. "
    "If the sections do not contain the answer, say so instead of guessing."
)


@dataclass
class Answer:
    text: str
    nodes: list[Node] = field(default_factory=list)
    reasoning: str = ""


def parse_selection(raw: str) -> tuple[list[str], str]:
    """Extract ``node_ids`` and ``reasoning`` from a model reply."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return [], ""
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return [], ""
    ids = [str(i) for i in data.get("node_ids", []) if isinstance(i, (str, int))]
    return ids, str(data.get("reasoning", ""))


class VectorlessRAG:
    """Index a document as a tree, then let Claude reason its way to the answer."""

    def __init__(
        self, llm: LLM | None = None, *, max_nodes: int = 3, max_chars: int = 24000, deep: bool = False
    ) -> None:
        self._llm = llm
        self.max_nodes = max_nodes
        self.max_chars = max_chars
        self.deep = deep
        self.tree: Node | None = None

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = ClaudeLLM()
        return self._llm

    def index_text(self, text: str, title: str = "Document", summaries: bool = False) -> Node:
        """Build the tree; optionally add one-sentence Claude summaries (document prompt-cached)."""
        self.tree = build_tree(text, title)
        if summaries:
            cached = f"<document>\n{text}\n</document>"
            for node in self.tree.walk():
                if node is not self.tree:
                    prompt = SUMMARY_PROMPT.format(title=node.title, start=node.start_line, end=node.end_line)
                    node.summary = self.llm.complete(
                        "You write one-sentence section summaries.", prompt,
                        cache_prefix=cached, effort="low", max_tokens=2000,
                    )
        return self.tree

    def index_file(self, path: str | Path, summaries: bool = False) -> Node:
        path = Path(path)
        return self.index_text(path.read_text(encoding="utf-8"), path.stem, summaries)

    def retrieve(self, question: str) -> tuple[list[Node], str]:
        """Ask Claude which sections answer ``question``; returns nodes within ``max_chars``."""
        if self.tree is None:
            raise RuntimeError("index a document first")
        prompt = NAV_PROMPT.format(outline=outline(self.tree), question=question, max_nodes=self.max_nodes)
        ids, reasoning = parse_selection(self.llm.complete(NAV_SYSTEM, prompt, effort="low", max_tokens=4000))
        index = {node.node_id: node for node in self.tree.walk()}
        nodes: list[Node] = []
        seen: set[str] = set()
        used = 0
        for node_id in ids:
            node = index.get(node_id)
            if node is None or node_id in seen:
                continue
            size = len(section_text(node))
            if nodes and used + size > self.max_chars:
                break
            nodes.append(node)
            seen.add(node_id)
            used += size
        if self.deep:
            nodes = self._descend(question, nodes, index)
        return nodes[: self.max_nodes], reasoning

    def _descend(self, question: str, nodes: list[Node], index: dict[str, Node]) -> list[Node]:
        """Re-run navigation inside large chosen sections so only the relevant subsections are kept."""
        limit = self.max_chars // max(self.max_nodes, 1)
        refined: list[Node] = []
        for node in nodes:
            if not node.children or len(section_text(node)) <= limit:
                refined.append(node)
                continue
            prompt = NAV_PROMPT.format(outline=outline(node), question=question, max_nodes=self.max_nodes)
            ids, _ = parse_selection(self.llm.complete(NAV_SYSTEM, prompt, effort="low", max_tokens=4000))
            inside = {n.node_id for n in node.walk()} - {node.node_id}
            picked = [index[i] for i in dict.fromkeys(ids) if i in inside]
            refined += picked or [node]
        return refined

    def ask(self, question: str) -> Answer:
        """Navigate the tree, then answer from the chosen sections with [node_id] citations."""
        nodes, reasoning = self.retrieve(question)
        if not nodes:
            return Answer("No relevant section found in the document.", [], reasoning)
        sections = "\n\n".join(
            f'<section id="{n.node_id}" title="{n.title}">\n{section_text(n)}\n</section>' for n in nodes
        )
        text = self.llm.complete(ANSWER_SYSTEM, f"{sections}\n\nQuestion: {question}", effort="medium")
        return Answer(text, nodes, reasoning)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(to_dict(self.tree), indent=1))

    @classmethod
    def load(cls, path: str | Path, llm: LLM | None = None, **options) -> VectorlessRAG:
        rag = cls(llm, **options)
        rag.tree = from_dict(json.loads(Path(path).read_text()))
        return rag
