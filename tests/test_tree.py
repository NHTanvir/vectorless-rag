from vectorless_rag.tree import build_tree, from_dict, outline, section_text, to_dict

DOC = """Intro paragraph.

# Installation
Run pip install.

## Windows
Use PowerShell.

```bash
# not a heading
```

# Billing
Invoices are sent monthly.
"""


def test_headings_become_nested_nodes():
    root = build_tree(DOC, "Guide")
    titles = [(n.node_id, n.title, n.level) for n in root.walk()]
    assert titles == [("0000", "Guide", 0), ("0001", "Installation", 1), ("0002", "Windows", 2), ("0003", "Billing", 1)]
    windows = root.children[0].children[0]
    assert "# not a heading" in windows.text and windows.start_line == 6
    assert root.text == "Intro paragraph."


def test_outline_and_section_text():
    root = build_tree(DOC)
    lines = outline(root).splitlines()
    assert lines[1] == "  0002 | Windows — Use PowerShell. ```bash # not a heading ```"
    assert "## Windows" in section_text(root.children[0])


def test_plain_text_is_split_into_parts():
    text = "\n\n".join("word " * 100 for _ in range(10))
    root = build_tree(text, part_chars=1200)
    assert len(root.children) > 1 and root.children[0].title == "Part 1"


def test_round_trip():
    root = build_tree(DOC)
    assert from_dict(to_dict(root)) == root
