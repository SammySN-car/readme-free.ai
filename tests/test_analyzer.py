import analyzer


def test_links_file_with_bom_comments_and_blank_lines(tmp_path):
    path = tmp_path / "links.txt"
    path.write_bytes(
        "\ufeff1AbC_d-9\n"
        "\n"
        "   # indented comment\n"
        "# comment\n"
        "  https://drive.google.com/file/d/XyZ/view  \r\n".encode("utf-8"))
    assert analyzer.read_links_file(str(path)) == [
        "1AbC_d-9",
        "https://drive.google.com/file/d/XyZ/view",
    ]


def test_validate_report_flags_missing_sections_leaks_and_order():
    report = (
        "## Executive Summary\n## Action Items\n## Performance Scorecard\n"
        "## Topic Competency Matrix\n## Key Technical Questions\n## Audit Notes\n"
        "## Chronological log\n### [05:00 – 06:00] — B\n### [01:00 – 02:00] — A\n"
    )
    assert analyzer.validate_report(report) == ["1 chapter(s) out of chronological order"]
    warnings = analyzer.validate_report("## Executive Summary\nCRITICAL RULES apply")
    assert any(w.startswith("missing sections:") for w in warnings)
    assert any("leakage" in w for w in warnings)
