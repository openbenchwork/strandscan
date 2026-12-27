"""Gate freshness and tamper-detection tests."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FILES = [
    "repro.json",
    "precision.json",
    "recall.json",
    "repair.json",
    "controls.json",
]


def _load_gate() -> ModuleType:
    path = ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("strandscan_check_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_reports(tmp_path: Path) -> None:
    for name in FILES:
        shutil.copy2(REPORTS / name, tmp_path / name)


def test_checked_in_gate_matches_fresh_computation() -> None:
    module = _load_gate()
    stored = json.loads((REPORTS / "gate.json").read_text(encoding="utf-8"))
    fresh = module.build_gate()
    assert fresh == stored
    assert fresh["gate_passed"] is True
    assert fresh["all_success_passed"] is True
    assert fresh["kill_triggered"] is False
    assert all(c["passed"] for c in fresh["criteria"])
    assert all(not k["triggered"] for k in fresh["kill_criteria"])
    assert module.render(fresh) == (REPORTS / "gate.json").read_text(encoding="utf-8")


def test_reports_are_complete_and_clean() -> None:
    for name in FILES + ["gate.json"]:
        path = REPORTS / name
        assert path.is_file(), name
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text
        assert "/tmp/" not in text


def test_tampered_repro_triggers_s1_and_k1(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    repro = json.loads((tmp_path / "repro.json").read_text(encoding="utf-8"))
    repro["pgvector_reproduced_seeds"] = 4
    (tmp_path / "repro.json").write_text(json.dumps(repro), encoding="utf-8")
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    assert {c["id"]: c for c in gate["criteria"]}["S1"]["passed"] is False
    assert {k["id"]: k for k in gate["kill_criteria"]}["K1"]["triggered"] is True


def test_tampered_repair_and_controls_fail(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    repair = json.loads((tmp_path / "repair.json").read_text(encoding="utf-8"))
    repair["non_duplicate"]["restoration_fraction"] = 0.8
    repair["non_duplicate"]["previously_reachable_lost"] = 1
    repair["overall"]["new_stranded_cases"] = 1
    (tmp_path / "repair.json").write_text(json.dumps(repair), encoding="utf-8")
    controls = json.loads((tmp_path / "controls.json").read_text(encoding="utf-8"))
    controls["total_findings"] = 1
    controls["zero_finding_controls"] = controls["total_controls"] - 1
    (tmp_path / "controls.json").write_text(json.dumps(controls), encoding="utf-8")
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S4"]["passed"] is False
    assert crit["S5"]["passed"] is False
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert kills["K2"]["triggered"] is True


def test_missing_reports_fail_gate(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate()
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    assert gate["kill_triggered"] is True
    assert all(not c["passed"] for c in gate["criteria"])
