from vectorless_rag.cli import main

DOC = "# Plans\nOverview.\n\n## Free\nOne project.\n\n## Pro\n12 USD.\n\n# Support\nEmail.\n"


def test_outline_depth_hides_subsections(tmp_path, capsys):
    doc = tmp_path / "plans.md"
    doc.write_text(DOC)
    tree = str(tmp_path / "tree.json")
    main(["index", str(doc), "-o", tree])
    capsys.readouterr()
    assert main(["outline", tree, "--depth", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["0001 | Plans — Overview.", "0004 | Support — Email."]
