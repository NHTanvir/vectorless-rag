"""Index the sample handbook and ask a question (needs ANTHROPIC_API_KEY)."""

from pathlib import Path

from vectorless_rag import VectorlessRAG, outline

rag = VectorlessRAG()
rag.index_file(Path(__file__).with_name("handbook.md"))
print(outline(rag.tree))

answer = rag.ask("How fast does support answer Pro customers?")
print(answer.text)
print("sections:", [node.title for node in answer.nodes])
