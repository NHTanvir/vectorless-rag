import sys
import types

from vectorless_rag import VectorlessRAG


class Page:
    def __init__(self, text):
        self.text = text

    def extract_text(self):
        return self.text


class FakeReader:
    def __init__(self, path):
        self.pages = [Page("Welcome to the report."), Page(""), Page("Revenue grew 8% in Q3.")]


def test_pdf_pages_become_sections(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pypdf", types.SimpleNamespace(PdfReader=FakeReader))
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    root = VectorlessRAG().index_file(pdf)
    assert root.title == "report"
    assert [n.title for n in root.children] == ["Page 1", "Page 3"]
    assert root.children[1].text == "Revenue grew 8% in Q3."
