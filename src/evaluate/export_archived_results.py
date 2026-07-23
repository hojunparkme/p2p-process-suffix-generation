"""Export archived prediction sequences and recomputed metrics to CSV."""

from __future__ import annotations

import csv
import pickle
import sys
from pathlib import Path

EVALUATE_DIR = Path(__file__).resolve().parent
if str(EVALUATE_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATE_DIR))

from compute_metrics import (  # noqa: E402
    METHOD_FILES,
    RAW_RESULTS_DIR,
    REPO_ROOT,
    dl_similarity,
    f1_multiset,
    load_qid_to_event,
)


def load_rows(path: Path, method: str, qid_to_event: dict[str, str]) -> list[dict]:
    with path.open("rb") as file:
        payload = pickle.load(file)
    results = payload["results"]
    items = (
        [(record.get("qa_id"), record) for record in results]
        if isinstance(results, list)
        else list(results.items())
    )

    rows: list[dict] = []
    for qa_id, record in items:
        answer = list(record.get("answer", []))
        prediction = list(record.get("generated", record.get("predicted", [])))
        error = record.get("error", "")
        has_prediction = "answer" in record and (
            "generated" in record or "predicted" in record
        )
        rows.append(
            {
                "method": method,
                "qa_id": qa_id,
                "event": record.get("event") or qid_to_event.get(str(qa_id), ""),
                "given": " -> ".join(record.get("given", [])),
                "answer": " -> ".join(answer),
                "prediction": " -> ".join(prediction),
                "f1": f"{f1_multiset(prediction, answer):.6f}" if has_prediction else "",
                "dl_similarity": (
                    f"{dl_similarity(answer, prediction):.6f}" if has_prediction else ""
                ),
                "status": "ok" if has_prediction else "error",
                "error": error,
            }
        )
    return rows


def main() -> None:
    qid_to_event = load_qid_to_event(REPO_ROOT / "data" / "qa_dataset_final.pkl")
    all_rows: list[dict] = []
    for method, filename in METHOD_FILES.items():
        all_rows.extend(load_rows(RAW_RESULTS_DIR / filename, method, qid_to_event))

    output = REPO_ROOT / "results" / "archived_predictions.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(all_rows[0].keys()), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved {len(all_rows)} rows to {output}")


if __name__ == "__main__":
    main()
