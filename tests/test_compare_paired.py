import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.compare_paired import compare

ROOT = Path(__file__).resolve().parents[1]


def record(strategy, qid="q1", recall=1, truncated=False):
    return {
        "question_id": qid,
        "strategy": strategy,
        "recall": recall,
        "context_truncated": truncated,
    }


def test_committed_results_report():
    data = json.loads((ROOT / "results/results.json").read_text(encoding="utf-8"))

    report = compare(data, "hierarchical-250-1000", "fixed-500-0")

    assert "Matched questions: 60" in report
    assert "| Mean recall | 0.9167 | 0.8000 | +11.67 pp |" in report
    assert "| Full gold-evidence recall | 55/60 | 48/60 | +7 questions |" in report
    assert "| Generator context truncated | 55/60 | 41/60 | +14 questions |" in report
    assert "7 higher, 0 lower, and 53 tied" in report
    assert "16 candidate only, 2 baseline only, 39 both, 3 neither" in report


def test_matches_by_id_and_accepts_fractional_recall():
    data = [
        record("candidate", "first", recall=0.5, truncated=True),
        record("candidate", "second", recall=1, truncated=False),
        record("baseline", "second", recall=0.5, truncated=True),
        record("baseline", "first", recall=1, truncated=False),
    ]

    report = compare(data, "candidate", "baseline")

    assert "| Mean recall | 0.7500 | 0.7500 | +0.00 pp |" in report
    assert "1 higher, 1 lower, and 0 tied" in report
    assert "1 candidate only, 1 baseline only, 0 both, 0 neither" in report


def test_equal_row_counts_do_not_make_an_unmatched_pair_valid():
    with pytest.raises(ValueError, match=r"candidate-only \['q1'\]; baseline-only \['q2'\]"):
        compare([record("candidate"), record("baseline", "q2")], "candidate", "baseline")


def test_rejects_duplicate_within_strategy():
    data = [record("candidate"), record("candidate"), record("baseline")]
    with pytest.raises(ValueError, match="duplicate question_id"):
        compare(data, "candidate", "baseline")


@pytest.mark.parametrize(("invalid", "error"), [
    (None, "row 1 must be an object"),
    (record("", "q1"), "strategy must be a non-empty string"),
    (record("candidate", ""), "question_id must be a non-empty string"),
    (record("candidate", recall=True), "recall must be a number"),
    (record("candidate", recall=1.1), "recall must be a number"),
    (record("candidate", recall=float("nan")), "recall must be a number"),
    (record("candidate", truncated=1), "context_truncated must be true or false"),
    ({"strategy": "candidate", "question_id": "q1", "recall": 1},
     "context_truncated must be true or false"),
])
def test_rejects_invalid_rows(invalid, error):
    with pytest.raises(ValueError, match=error):
        compare([invalid, record("baseline")], "candidate", "baseline")


def test_requires_distinct_existing_strategies():
    with pytest.raises(ValueError, match="candidate and baseline must differ"):
        compare([record("candidate")], "candidate", "candidate")
    with pytest.raises(ValueError, match="'baseline' not present"):
        compare([record("candidate")], "candidate", "baseline")


def test_cli_fails_without_emitting_partial_report(tmp_path):
    path = tmp_path / "unmatched.json"
    path.write_text(json.dumps([record("candidate"), record("baseline", "q2")]))
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/compare_paired.py"), "--results", str(path),
         "--candidate", "candidate", "--baseline", "baseline"],
        capture_output=True, text=True, check=False,
    )

    assert result.returncode != 0
    assert not result.stdout
    assert "question IDs differ" in result.stderr
