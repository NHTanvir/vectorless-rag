import json

from vectorless_rag import cli
from vectorless_rag.pipeline import VectorlessRAG

DOC = "# Setup\nInstall with pip.\n\n# Pricing\nPro costs 12 USD.\n"


class FakeLLM:
    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000):
        if "<outline>" in prompt:
            return '{"node_ids": ["0002"], "reasoning": "prices live here"}'
        return "Pro costs 12 USD [0002]."


def test_ask_json_output(tmp_path, capsys, monkeypatch):
    rag = VectorlessRAG(FakeLLM())
    rag.index_text(DOC, "Guide")
    rag.save(tmp_path / "tree.json")
    monkeypatch.setattr("vectorless_rag.pipeline.ClaudeLLM", FakeLLM)
    assert cli.main(["ask", str(tmp_path / "tree.json"), "price?", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["answer"].endswith("[0002].")
    assert data["sections"] == [{"node_id": "0002", "title": "Pricing", "lines": [4, 5]}]
    assert data["reasoning"] == "prices live here"
