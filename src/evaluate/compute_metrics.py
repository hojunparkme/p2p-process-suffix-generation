"""Recompute metrics from the archived per-instance predictions.

The raw pickle archives preserve the original run records. Reported scores are
always recomputed from the stored ground-truth and predicted activity sequences;
legacy score fields inside the raw LLM archives are intentionally ignored.

One LLM-only instance (qa_id 10) contains a transient API 529 failure. For the
included archive, F1 and DL are averaged over 179 valid outputs, while perfect-match
and perfect-recall rates use all 180 evaluation instances and count the failed case as
neither. The README separately reports the completed 180-instance thesis run.

Run from the repository root::

    python src/evaluate/compute_metrics.py
    python src/evaluate/compute_metrics.py --json-out results/metrics_from_archive.json
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_RESULTS_DIR = REPO_ROOT / "results" / "raw"
METHOD_FILES = {
    "SuTraN": "sutran_results.pkl",
    "Tax LSTM": "tax_lstm_results.pkl",
    "LLM-only": "llm_only_results.pkl",
    "TPGLR": "tpglr_results.pkl",
}
EVENT_CATEGORIES = [
    "Cancel Invoice Receipt",
    "Change Delivery Indicator",
    "Change Price",
    "Change Quantity",
    "Remove Payment Block",
    "Vendor creates debit memo",
]


def damerau_levenshtein_distance(left: Sequence[str], right: Sequence[str]) -> int:
    """Optimal-string-alignment distance with adjacent transpositions."""
    rows, columns = len(left), len(right)
    matrix = [[0] * (columns + 1) for _ in range(rows + 1)]
    for row in range(rows + 1):
        matrix[row][0] = row
    for column in range(columns + 1):
        matrix[0][column] = column

    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            cost = 0 if left[row - 1] == right[column - 1] else 1
            matrix[row][column] = min(
                matrix[row - 1][column] + 1,
                matrix[row][column - 1] + 1,
                matrix[row - 1][column - 1] + cost,
            )
            if (
                row > 1
                and column > 1
                and left[row - 1] == right[column - 2]
                and left[row - 2] == right[column - 1]
            ):
                matrix[row][column] = min(
                    matrix[row][column], matrix[row - 2][column - 2] + 1
                )
    return matrix[rows][columns]


def dl_similarity(left: Sequence[str], right: Sequence[str]) -> float:
    denominator = max(len(left), len(right))
    if denominator == 0:
        return 1.0
    distance = damerau_levenshtein_distance(left, right)
    return max(0.0, 1.0 - distance / denominator)


def f1_multiset(prediction: Sequence[str], answer: Sequence[str]) -> float:
    prediction_counts = Counter(prediction)
    answer_counts = Counter(answer)
    overlap = sum((prediction_counts & answer_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(prediction)
    recall = overlap / len(answer)
    return 2 * precision * recall / (precision + recall)


def recall_multiset(prediction: Sequence[str], answer: Sequence[str]) -> float:
    answer_counts = Counter(answer)
    if not answer_counts:
        return 1.0
    prediction_counts = Counter(prediction)
    overlap = sum((prediction_counts & answer_counts).values())
    return overlap / sum(answer_counts.values())


def load_qid_to_event(qa_path: Path) -> dict[str, str]:
    with qa_path.open("rb") as file:
        payload = pickle.load(file)
    records = payload["qa_dataset"]
    records = records if isinstance(records, list) else list(records.values())
    return {str(record["qa_id"]): record["event_name"] for record in records}


def load_instances(
    results_path: Path, qid_to_event: dict[str, str]
) -> tuple[list[tuple[str, list[str], list[str]]], int, int, list[str]]:
    with results_path.open("rb") as file:
        payload = pickle.load(file)
    results = payload["results"]
    items = (
        [(record.get("qa_id"), record) for record in results]
        if isinstance(results, list)
        else list(results.items())
    )

    rows: list[tuple[str, list[str], list[str]]] = []
    failed_ids: list[str] = []
    for qa_id, record in items:
        if "answer" not in record or (
            "generated" not in record and "predicted" not in record
        ):
            failed_ids.append(str(qa_id))
            continue
        prediction = record.get("generated", record.get("predicted"))
        event = record.get("event") or qid_to_event.get(str(qa_id))
        if event is None:
            raise KeyError(f"No event category found for qa_id={qa_id}")
        rows.append((event, list(record["answer"]), list(prediction)))
    return rows, len(rows), len(items), failed_ids


def overall_metrics(
    rows: Sequence[tuple[str, list[str], list[str]]], n_total: int
) -> dict[str, float | int]:
    dls = [dl_similarity(answer, prediction) for _, answer, prediction in rows]
    f1s = [f1_multiset(prediction, answer) for _, answer, prediction in rows]
    perfect_match = sum(
        1 for _, answer, prediction in rows if prediction == answer
    )
    perfect_recall = sum(
        1
        for _, answer, prediction in rows
        if recall_multiset(prediction, answer) >= 1.0 - 1e-12
    )
    return {
        "f1": fmean(f1s),
        "dl_similarity": fmean(dls),
        "perfect_match": perfect_match,
        "perfect_recall": perfect_recall,
        "n_total": n_total,
    }


def per_category_metrics(
    rows: Sequence[tuple[str, list[str], list[str]]]
) -> dict[str, dict[str, float | int] | None]:
    grouped: defaultdict[str, list[tuple[list[str], list[str]]]] = defaultdict(list)
    for event, answer, prediction in rows:
        grouped[event].append((answer, prediction))

    output: dict[str, dict[str, float | int] | None] = {}
    for category in EVENT_CATEGORIES:
        pairs = grouped.get(category, [])
        if not pairs:
            output[category] = None
            continue
        output[category] = {
            "f1": fmean(f1_multiset(prediction, answer) for answer, prediction in pairs),
            "dl_similarity": fmean(
                dl_similarity(answer, prediction) for answer, prediction in pairs
            ),
            "n_valid": len(pairs),
        }
    return output


def compute_all(results_dir: Path, qa_path: Path) -> dict:
    qid_to_event = load_qid_to_event(qa_path)
    output = {
        "source": "archived predictions included in this repository",
        "metric_definition": {
            "f1": "multiset overlap F1",
            "dl_similarity": "1 - optimal-string-alignment distance / max sequence length",
            "perfect_match": "exact activity content and order",
            "perfect_recall": "all ground-truth activity occurrences are present",
        },
        "methods": {},
    }

    for method, filename in METHOD_FILES.items():
        rows, n_valid, n_total, failed_ids = load_instances(
            results_dir / filename, qid_to_event
        )
        output["methods"][method] = {
            "n_valid": n_valid,
            "n_total": n_total,
            "failed_qa_ids": failed_ids,
            "overall": overall_metrics(rows, n_total),
            "per_category": per_category_metrics(rows),
        }
    return output


def print_report(report: dict) -> None:
    methods = report["methods"]

    print("\n" + "=" * 68)
    print("TABLE 1  Overall performance from included archives")
    print("=" * 68)
    print(
        f"{'Method':12s} {'F1':>7} {'DL sim':>8} "
        f"{'Perfect match':>16} {'Perfect recall':>16} {'Valid':>9}"
    )
    for method in METHOD_FILES:
        entry = methods[method]
        overall = entry["overall"]
        n_total = entry["n_total"]
        print(
            f"{method:12s} {overall['f1']:.3f}  {overall['dl_similarity']:.3f}   "
            f"{overall['perfect_match']:>3}/{n_total} "
            f"({overall['perfect_match']/n_total*100:4.1f}%)  "
            f"{overall['perfect_recall']:>3}/{n_total} "
            f"({overall['perfect_recall']/n_total*100:4.1f}%)  "
            f"{entry['n_valid']:>3}/{n_total:<3}"
        )

    print("\n" + "=" * 68)
    print("TABLE 2  Per-category performance (F1 / DL similarity)")
    print("=" * 68)
    header = f"{'Event category':27s}" + "".join(
        f"{method:>18s}" for method in METHOD_FILES
    )
    print(header)
    for category in EVENT_CATEGORIES:
        cells = []
        for method in METHOD_FILES:
            values = methods[method]["per_category"][category]
            cells.append(
                f"{values['f1']:.3f} / {values['dl_similarity']:.3f}"
                if values
                else "-"
            )
        print(f"{category:27s}" + "".join(f"{cell:>18s}" for cell in cells))

    print("\nArchive notes:")
    for method in METHOD_FILES:
        entry = methods[method]
        if entry["failed_qa_ids"]:
            failed = ", ".join(entry["failed_qa_ids"])
            print(
                f"- {method}: {entry['n_valid']}/{entry['n_total']} valid outputs; "
                f"failed qa_id(s): {failed}."
            )
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=RAW_RESULTS_DIR)
    parser.add_argument("--qa", type=Path, default=REPO_ROOT / "data" / "qa_dataset_final.pkl")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = compute_all(args.results_dir, args.qa)
    print_report(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved: {args.json_out}")


if __name__ == "__main__":
    main()
