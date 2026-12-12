import json

from vectorless_rag import VectorlessRAG, parse_selection
from vectorless_rag.cli import main

DOC = "# Setup\nInstall with pip.\n\n# Pricing\nThe Pro plan costs 12 USD per month.\n\n# Support\nEmail us.\n"


class FakeLLM:
    def __init__(self, picks=("0002",)):
        self.picks = list(picks)
        self.prompts = []

    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000):
        self.prompts.append(prompt)
        if cache_prefix:
            return "One-sentence summary."
        if "<outline>" in prompt:
            return "Sure: " + json.dumps({"node_ids": self.picks + ["9999"], "reasoning": "pricing section"})
        return "The Pro plan costs 12 USD per month [0002]."


def test_parse_selection_handles_noise():
    assert parse_selection('x {"node_ids": ["0001", 2], "reasoning": "r"} y') == (["0001", "2"], "r")
    assert parse_selection("nope") == ([], "")


def test_ask_navigates_and_cites(tmp_path):
    llm = FakeLLM()
    rag = VectorlessRAG(llm)
    rag.index_text(DOC, "Handbook", summaries=True)
    assert all(n.summary for n in rag.tree.children)
    answer = rag.ask("How much is Pro?")
    assert [n.title for n in answer.nodes] == ["Pricing"] and answer.reasoning == "pricing section"
    assert "[0002]" in answer.text and '<section id="0002"' in llm.prompts[-1]
    rag.save(tmp_path / "tree.json")
    assert VectorlessRAG.load(tmp_path / "tree.json").tree == rag.tree


def test_cli_index_and_outline(tmp_path, capsys):
    doc = tmp_path / "guide.md"
    doc.write_text(DOC)
    out = str(tmp_path / "tree.json")
    assert main(["index", str(doc), "-o", out]) == 0
    assert main(["outline", out]) == 0
    printed = capsys.readouterr().out
    assert "indexed 3 sections" in printed and "0002 | Pricing" in printed
