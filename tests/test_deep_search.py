from vectorless_rag import VectorlessRAG

DOC = "# Manual\n" + "intro " * 50 + "\n\n## Install\nUse pip.\n\n## Uninstall\nUse pip uninstall.\n\n# FAQ\nAsk us.\n"


class TwoStepLLM:
    def __init__(self):
        self.nav_calls = 0

    def complete(self, system, prompt, *, cache_prefix=None, effort=None, max_tokens=16000):
        if "<outline>" not in prompt:
            return "Use pip uninstall [0003]."
        self.nav_calls += 1
        return '{"node_ids": ["0001"]}' if self.nav_calls == 1 else '{"node_ids": ["0003", "0004"]}'


def test_deep_search_narrows_to_subsection():
    llm = TwoStepLLM()
    rag = VectorlessRAG(llm, max_chars=300, deep=True)
    rag.index_text(DOC)
    answer = rag.ask("How do I uninstall?")
    assert [n.title for n in answer.nodes] == ["Uninstall"]
    assert llm.nav_calls == 2


def test_shallow_search_keeps_parent():
    rag = VectorlessRAG(TwoStepLLM(), max_chars=300)
    rag.index_text(DOC)
    assert [n.title for n in rag.ask("How do I uninstall?").nodes] == ["Manual"]
