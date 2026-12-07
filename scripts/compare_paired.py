#!/usr/bin/env python3
"""Compare retained recall and context truncation on matched questions."""

import argparse
import json
from collections import Counter
from pathlib import Path


def index_records(data):
    """Validate the fields used by the comparison and index by strategy and question."""
    records = data.get("records") if isinstance(data, dict) else data
    if not isinstance(records, list) or not records:
        raise ValueError("expected a non-empty list of records or an envelope containing one")

    by_strategy = {}
    for index, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f"row {index} must be an object")
        strategy = record.get("strategy")
        qid = record.get("question_id")
        if not isinstance(strategy, str) or not strategy.strip():
            raise ValueError(f"row {index}: strategy must be a non-empty string")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"row {index}: question_id must be a non-empty string")

        recall = record.get("recall")
        if type(recall) not in (int, float) or not 0 <= recall <= 1:
            raise ValueError(f"row {index}: recall must be a number in [0, 1]")
        truncated = record.get("context_truncated")
        if not isinstance(truncated, bool):
            raise ValueError(f"row {index}: context_truncated must be true or false")

        questions = by_strategy.setdefault(strategy, {})
        if qid in questions:
            raise ValueError(f"duplicate question_id {qid!r} for strategy {strategy!r}")
        questions[qid] = (recall, truncated)

    return by_strategy


def compare(data, candidate, baseline):
    """Produce a descriptive Markdown report without dropping unmatched questions."""
    if candidate == baseline:
        raise ValueError("candidate and baseline must differ")
    indexed = index_records(data)
    for strategy in (candidate, baseline):
        if strategy not in indexed:
            raise ValueError(f"strategy {strategy!r} not present in results")
    new, ref = indexed[candidate], indexed[baseline]
    if new.keys() != ref.keys():
        raise ValueError(
            f"question IDs differ: candidate-only {sorted(new.keys() - ref.keys())}; "
            f"baseline-only {sorted(ref.keys() - new.keys())}"
        )

    n = len(new)
    recall = Counter()
    truncation = Counter()
    for qid in sorted(new):
        new_recall, new_truncated = new[qid]
        ref_recall, ref_truncated = ref[qid]
        recall[(new_recall, ref_recall)] += 1
        truncation[(new_truncated, ref_truncated)] += 1

    new_mean = sum(a * count for (a, _), count in recall.items()) / n
    ref_mean = sum(b * count for (_, b), count in recall.items()) / n
    new_full = sum(count for (a, _), count in recall.items() if a == 1)
    ref_full = sum(count for (_, b), count in recall.items() if b == 1)
    higher = sum(count for (a, b), count in recall.items() if a > b)
    lower = sum(count for (a, b), count in recall.items() if a < b)
    new_trunc = truncation[True, True] + truncation[True, False]
    ref_trunc = truncation[True, True] + truncation[False, True]

    return (
        f"# Paired comparison: {candidate} vs {baseline}\n\n"
        f"Matched questions: {n}\n\n"
        "| Metric | Candidate | Baseline | Candidate minus baseline |\n"
        "|---|---:|---:|---:|\n"
        f"| Mean recall | {new_mean:.4f} | {ref_mean:.4f} | "
        f"{(new_mean - ref_mean) * 100:+.2f} pp |\n"
        f"| Full gold-evidence recall | {new_full}/{n} | {ref_full}/{n} | "
        f"{new_full - ref_full:+d} questions |\n"
        f"| Generator context truncated | {new_trunc}/{n} | {ref_trunc}/{n} | "
        f"{new_trunc - ref_trunc:+d} questions |\n\n"
        f"Question counts by paired recall were {higher} higher, {lower} lower, "
        f"and {n - higher - lower} tied for the candidate.\n\n"
        f"Paired truncation counts: {truncation[True, False]} candidate only, "
        f"{truncation[False, True]} baseline only, "
        f"{truncation[True, True]} both, {truncation[False, False]} neither.\n\n"
        "These counts describe the retained question set. Recall measures retrieval "
        "of gold evidence, and truncation measures the generator input budget. "
        "Both measures apply before answer evaluation.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/results.json"))
    parser.add_argument("--candidate", default="hierarchical-250-1000")
    parser.add_argument("--baseline", default="fixed-500-0")
    args = parser.parse_args()

    try:
        data = json.loads(args.results.read_text(encoding="utf-8"))
        report = compare(data, args.candidate, args.baseline)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(report, end="")


if __name__ == "__main__":
    main()
