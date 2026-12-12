"""Vectorless RAG: reasoning-based retrieval over a document tree, no embeddings."""

from .llm import LLM, ClaudeLLM
from .pipeline import Answer, VectorlessRAG, parse_selection
from .tree import Node, build_tree, outline, section_text

__version__ = "0.1.0"

__all__ = [
    "LLM",
    "Answer",
    "ClaudeLLM",
    "Node",
    "VectorlessRAG",
    "build_tree",
    "outline",
    "parse_selection",
    "section_text",
]
