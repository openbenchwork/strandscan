"""CLI tests using a synthetic graph behind monkeypatched read_index."""

from __future__ import annotations

import json

from strandscan.cli import main
from strandscan.graph import HnswGraph


def _findings_graph() -> HnswGraph:
    return HnswGraph(
        engine="faiss",
        n_nodes=5,
        entry=0,
        max_level=0,
        level0=[[1], [0], [3], [2], [0]],
        deleted=[False] * 5,
        node_tokens=[[str(i)] for i in range(5)],
    )


def test_versions(capsys) -> None:
    assert main(["versions"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["package"] == "strandscan"
    assert data["version"] == "0.1.0"
    assert "faiss_cpu" in data
    assert "chromadb" in data


def test_audit_json_text_and_fail_flag(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "strandscan.cli.read_index", lambda engine, path: _findings_graph()
    )
    assert main(["audit", "--engine", "faiss", "--path", "fake.index", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["finding_count"] == 3
    summary = payload["summary"]
    assert summary["never_reachable_rows"] == 3
    assert summary["n_live_rows"] == 5
    assert payload["strongly_connected"] is False

    assert main(["audit", "--engine", "faiss", "--path", "fake.index"]) == 0
    text = capsys.readouterr().out
    assert "never_reachable: 3" in text
    assert "never_reachable sample: 2, 3, 4" in text

    assert (
        main(
            [
                "audit",
                "--engine",
                "faiss",
                "--path",
                "fake.index",
                "--fail-on-findings",
            ]
        )
        == 1
    )


def test_repair_plan_json_text_and_fail_flag(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "strandscan.cli.read_index", lambda engine, path: _findings_graph()
    )
    code = main(
        [
            "repair-plan",
            "--engine",
            "faiss",
            "--path",
            "fake.index",
            "--json",
            "--fail-if-not-restored",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["original_unchanged"] is True
    assert payload["summary"]["verified"] is True
    assert payload["summary"]["restored_rows"] == 3
    assert payload["summary"]["previously_reachable_lost"] == 0
    assert payload["summary"]["new_stranded_rows"] == 0

    assert main(["repair-plan", "--engine", "faiss", "--path", "fake.index"]) == 0
    text = capsys.readouterr().out
    assert "verified: True" in text
    assert "original_unchanged: True" in text


def test_reader_errors_return_two(monkeypatch, capsys) -> None:
    def fail(engine, path):
        raise OSError("missing index")

    monkeypatch.setattr("strandscan.cli.read_index", fail)
    assert main(["audit", "--engine", "faiss", "--path", "x"]) == 2
    assert "strandscan: error:" in capsys.readouterr().err
    assert main(["repair-plan", "--engine", "faiss", "--path", "x"]) == 2
