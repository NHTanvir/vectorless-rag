"""Document tree: Markdown headings become a navigable table of contents."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_PARAGRAPHS = re.compile(r"\n\s*\n")


@dataclass
class Node:
    node_id: str
    title: str
    level: int
    text: str = ""
    summary: str = ""
    start_line: int = 0
    end_line: int = 0
    children: list[Node] = field(default_factory=list)

    def walk(self) -> Iterator[Node]:
        """Depth-first iteration over this node and its descendants."""
        yield self
        for child in self.children:
            yield from child.walk()


def build_tree(text: str, title: str = "Document", part_chars: int = 3000) -> Node:
    """Parse Markdown headings into a tree; heading-less text is split into "Part k" nodes."""
    lines = text.splitlines()
    root = Node("0000", title, 0, start_line=1, end_line=len(lines))
    stack, current, body, counter, in_fence = [root], root, [], 0, False
    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if not match:
            body.append(line)
            continue
        current.text, current.end_line = "\n".join(body).strip(), number - 1
        counter += 1
        current = Node(f"{counter:04d}", match.group(2), len(match.group(1)), start_line=number)
        while stack[-1].level >= current.level:
            stack.pop()
        stack[-1].children.append(current)
        stack.append(current)
        body = []
    current.text, current.end_line = "\n".join(body).strip(), len(lines)
    if not root.children and len(root.text) > part_chars:
        parts, buffer = [], ""
        for paragraph in (p.strip() for p in _PARAGRAPHS.split(root.text) if p.strip()):
            if buffer and len(buffer) + len(paragraph) > part_chars:
                parts.append(buffer)
                buffer = paragraph
            else:
                buffer = f"{buffer}\n\n{paragraph}" if buffer else paragraph
        parts.append(buffer)
        root.children = [Node(f"{i:04d}", f"Part {i}", 1, text=p) for i, p in enumerate(parts, 1)]
        root.text = ""
    return root


def section_text(node: Node) -> str:
    """The node's heading, body and all nested subsections as Markdown."""
    parts = [f"{'#' * max(node.level, 1)} {node.title}", node.text]
    parts += [section_text(child) for child in node.children]
    return "\n\n".join(p for p in parts if p)


def outline(root: Node, max_depth: int = 6) -> str:
    """One line per section: ``node_id | title — summary`` indented by heading level."""
    lines = []
    for node in root.walk():
        if node is root or node.level > max_depth:
            continue
        preview = node.summary or " ".join(node.text.split())[:160]
        line = f"{'  ' * (node.level - 1)}{node.node_id} | {node.title}"
        lines.append(f"{line} — {preview}" if preview else line)
    return "\n".join(lines)


def to_dict(node: Node) -> dict:
    return asdict(node)


def from_dict(data: dict) -> Node:
    children = [from_dict(child) for child in data.get("children", [])]
    return Node(**{**data, "children": children})
