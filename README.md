# vectorless-rag — Vectorless RAG in Python (no vector database, no embeddings)

[![CI](https://github.com/NHTanvir/vectorless-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NHTanvir/vectorless-rag/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**vectorless-rag** is a reasoning-based retrieval-augmented generation (RAG) library for Python: instead of chunking a document into embeddings, it turns the document into a table-of-contents tree and lets Claude *navigate* that tree to the sections that answer your question — then answers with section citations. It is for developers working with long, structured documents (manuals, reports, contracts, specs) who want explainable retrieval without running a vector database.

## What is vectorless RAG?

Vector RAG retrieves chunks that are *similar* to the question. Vectorless (reasoning-based) RAG retrieves sections that are *relevant*: the model reads the document outline the way a person scans a table of contents and decides where the answer must be. The approach was popularized by [PageIndex](https://github.com/VectifyAI/PageIndex); this repo is a small, independent, readable implementation built on Claude.

## How does it work?

1. **Parse** the document's Markdown headings into a tree (heading-less text is split into "Part k" sections).
2. **Summarize** (optional): Claude writes a one-sentence summary per section, with the full document sent once as a prompt-cached prefix.
3. **Navigate**: Claude reads the outline (`node_id | title — summary`) plus your question and returns the best section ids with its reasoning.
4. **Answer**: the chosen sections (with their subsections) are sent to Claude, which answers and cites `[node_id]`.

```mermaid
flowchart LR
    D[Document] --> T[Heading tree]
    T --> S[Optional Claude summaries]
    S --> O[Outline]
    Q[Question] --> N[Claude picks sections]
    O --> N
    N --> A[Claude answer with section citations]
```

## Quickstart

```bash
pip install git+https://github.com/NHTanvir/vectorless-rag
export ANTHROPIC_API_KEY=sk-ant-...

vectorless-rag index handbook.md -o tree.json --summaries
vectorless-rag outline tree.json
vectorless-rag ask tree.json "How much does the Pro plan cost?"
```

```python
from vectorless_rag import VectorlessRAG

rag = VectorlessRAG()                  # Claude (claude-opus-5-5) via ANTHROPIC_API_KEY
rag.index_file("handbook.md", summaries=True)
answer = rag.ask("How much does the Pro plan cost?")
print(answer.text)                     # "The Pro plan costs 12 USD per month [0002]."
print([n.title for n in answer.nodes], answer.reasoning)
```

## Vectorless RAG vs. vector RAG

| | Vector RAG | Vectorless RAG (this repo) |
|---|---|---|
| Index | chunk embeddings in a vector DB | heading tree saved as JSON |
| Retrieval | nearest-neighbour similarity | LLM reasoning over the outline |
| Explainability | similarity scores | section ids + a written reason |
| Infrastructure | embedding model + vector store | none beyond the Claude API |
| Best for | many short, unstructured docs | long, well-structured documents |
| Cost per query | very low | one extra (small) LLM call |

## Deep tree search

Large sections can hide the answer in one subsection. With `deep=True` (CLI: `--deep`), every chosen section whose text exceeds its share of `max_chars` is navigated again using only its own sub-outline, so the answer step receives the precise subsections.

## Configuration

| Option | Default | Meaning |
|---|---|---|
| `VectorlessRAG(max_nodes=...)` | `3` | sections Claude may pick per question |
| `max_chars` | `24000` | cap on section text sent to the answer step |
| `index_text(..., summaries=True)` | `False` | add Claude summaries to the outline |
| `VECTORLESS_RAG_MODEL` env / `--model` | `claude-opus-5-5` | Claude model |

Navigation and summaries use `effort="low"`, answers use `effort="medium"`.

## FAQ

**Can you do RAG without a vector database?** Yes. Vectorless RAG keeps the document's own structure as the index and uses LLM reasoning to retrieve, so there is nothing to embed or store besides a JSON tree.

**Is vectorless RAG better than vector search?** For long, structured documents where the right section is findable from headings, reasoning-based navigation is often more precise and explainable. For huge collections of short, unstructured texts, embeddings are cheaper.

**What documents work best?** Markdown or text with meaningful headings: manuals, API docs, policies, financial and legal reports.

**How is this related to PageIndex?** Same idea — tree index plus LLM navigation — in a tiny dependency-light codebase using the Anthropic SDK. It is not affiliated with PageIndex.

**Does it support PDFs?** The core takes Markdown/text; convert PDFs first (for example with a PDF-to-Markdown tool).

## Limitations

- Retrieval quality depends on headings; flat text is split into generic parts.
- The whole outline goes into each navigation prompt, so extremely large outlines cost more.
- One document per tree.

## Contributing

Issues and pull requests are welcome. Run `pip install -e ".[dev]" && pytest` before opening a PR.

## License

MIT — see [LICENSE](LICENSE).

## Citation

Use GitHub's "Cite this repository" button (see [CITATION.cff](CITATION.cff)).
