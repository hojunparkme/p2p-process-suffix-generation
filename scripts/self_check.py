"""Repository integrity and consistency checks.

Run from any directory:

    python scripts/self_check.py

The script does not call external APIs and uses only the Python standard library.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import pickle
import re
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace


sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FRAMEWORK_SHA256 = "e7684c6f47fdddf96c3ad470616cc6a147bee48bac50b22ba7a1807cb9253350"
EXPECTED_CATEGORY_COUNTS = {
    "Cancel Invoice Receipt": 15,
    "Change Delivery Indicator": 21,
    "Change Price": 25,
    "Change Quantity": 66,
    "Remove Payment Block": 36,
    "Vendor creates debit memo": 17,
}
EXPECTED_ARCHIVE_ROUNDED = {
    "SuTraN": (0.529, 0.403, 180),
    "Tax LSTM": (0.634, 0.507, 180),
    "LLM-only": (0.786, 0.661, 179),
    "TPGLR": (0.839, 0.726, 180),
}


def project_files(root: Path):
    """Walk project files only, never installed environments or Git internals."""
    excluded = {".git", ".venv", "venv", ".pytest_cache", "build", "dist", ".mypy_cache", ".ruff_cache"}
    for directory, subdirs, names in os.walk(root, followlinks=False):
        subdirs[:] = [name for name in subdirs if name not in excluded and not name.endswith(".egg-info") and not (Path(directory) / name).is_symlink()]
        for name in names:
            path = Path(directory) / name
            if not path.is_symlink():
                yield path


class CheckFailure(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailure(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_required_files() -> None:
    required = [
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "DATA_LICENSE.md",
        "env.example",
        "assets/framework.png",
        "data/qa_dataset_final.pkl",
        "data/evaluation_instances.csv",
        "models/best_model.pt",
        "models/meta.pkl",
        "results/archived_predictions.csv",
        "results/metrics_from_archive.json",
        "results/raw/tpglr_results.pkl",
        "results/raw/llm_only_results.pkl",
        "results/raw/tax_lstm_results.pkl",
        "results/raw/sutran_results.pkl",
        "src/experiment/run_generation.py",
        "src/evaluate/compute_metrics.py",
        "src/evaluate/export_archived_results.py",
        "src/baselines/tax_lstm_torch.py",
        "src/baselines/sutran_qa_eval.py",
    ]
    missing = [path for path in required if not (REPO_ROOT / path).is_file()]
    require(not missing, f"Missing required files: {missing}")
    forbidden = [
        "meta.pkl",
        "src/experiment/claude_experiment_final2.py",
    ]
    present = [path for path in forbidden if (REPO_ROOT / path).exists()]
    require(not present, f"Legacy/duplicate files still present: {present}")

    bytecode_artifacts = [
        str(path.relative_to(REPO_ROOT))
        for path in project_files(REPO_ROOT)
        if path.name == "__pycache__" or path.suffix == ".pyc"
    ]
    require(not bytecode_artifacts, f"Generated Python artifacts present: {bytecode_artifacts}")


def check_framework() -> None:
    actual = sha256(REPO_ROOT / "assets" / "framework.png")
    require(
        actual == EXPECTED_FRAMEWORK_SHA256,
        "framework.png is not byte-identical to the original thesis figure",
    )


def check_readme_links() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\[[^\]]*\]\(([^)]+)\)", readme)
    missing = []
    for link in links:
        target = link.split("#", 1)[0]
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        if not (REPO_ROOT / target).exists():
            missing.append(link)
    require(not missing, f"README contains missing local links: {missing}")

    required_phrases = [
        "category-level performance",
        "experimental setup",
        "repository scope",
        "community assignments and transition tables precomputed during the study",
        "0.717",
        "legacy score fields",
    ]
    readme_lower = readme.lower()
    absent = [phrase for phrase in required_phrases if phrase not in readme_lower]
    require(not absent, f"README is missing required clarifications: {absent}")

    required_result_rows = [
        "| SuTraN | 0.529 | 0.403 |",
        "| Tax LSTM | 0.634 | 0.507 |",
        "| LLM-only | 0.786 | 0.663 |",
        "| **TPGLR** | **0.839** | **0.726** |",
        "| Cancel Invoice Receipt | 0.528 / 0.391 | 0.669 / 0.606 | 0.717 / 0.553 | **0.762 / 0.628** |",
        "| Change Delivery Indicator | 0.461 / 0.368 | 0.553 / 0.461 | 0.661 / 0.530 | **0.761 / 0.604** |",
        "| Change Price | 0.604 / 0.425 | 0.699 / 0.551 | 0.752 / 0.637 | **0.838 / 0.739** |",
        "| Change Quantity | 0.497 / 0.384 | 0.617 / 0.484 | 0.776 / 0.638 | **0.802 / 0.676** |",
        "| Remove Payment Block | 0.541 / 0.421 | 0.696 / 0.590 | 0.906 / 0.817 | **0.948 / 0.873** |",
        "| Vendor creates debit memo | 0.598 / 0.465 | 0.545 / 0.330 | 0.837 / 0.733 | **0.914 / 0.832** |",
        "| **TPGLR** | **75 / 180 (41.7%)** | **118 / 180 (65.6%)** |",
        "largest F1 gain over LLM-only (**+0.100**)",
        "largest DL-similarity gain (**+0.102**)",
    ]
    missing_rows = [row for row in required_result_rows if row not in readme]
    require(not missing_rows, f"README result tables/interpretation changed unexpectedly: {missing_rows}")


def check_citation_metadata() -> None:
    text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    required_lines = [
        "cff-version: 1.2.0",
        "type: software",
        "license: MIT",
        "repository-code:",
        "preferred-citation:",
        'thesis-type: "Master\'s thesis"',
        "Soongsil University",
        "year: 2026",
    ]
    missing = [line for line in required_lines if line not in text]
    require(not missing, f"CITATION.cff is missing required metadata: {missing}")


def qa_field_matches(key: str, actual: str | None, expected: str) -> bool:
    """Ignore checkout-dependent line endings only in multiline business queries."""
    if key == "business_context_query" and actual is not None:
        return actual.replace("\r\n", "\n") == expected.replace("\r\n", "\n")
    return actual == expected


def check_qa_data() -> list[dict]:
    with (REPO_ROOT / "data" / "qa_dataset_final.pkl").open("rb") as file:
        payload = pickle.load(file)
    require("qa_dataset" in payload, "qa_dataset_final.pkl has no qa_dataset key")
    records_obj = payload["qa_dataset"]
    records = list(records_obj.values()) if isinstance(records_obj, dict) else list(records_obj)
    require(len(records) == 180, f"Expected 180 QA instances, found {len(records)}")

    ids = [record["qa_id"] for record in records]
    require(len(ids) == len(set(ids)), "Duplicate qa_id values found")
    counts = Counter(record["event_name"] for record in records)
    require(dict(counts) == EXPECTED_CATEGORY_COUNTS, f"Unexpected category counts: {counts}")

    activities: set[str] = set()
    communities: set[int] = set()
    leaked = []
    invalid_sequences = []
    for record in records:
        given = tuple(record["given"])
        answer = tuple(record["answer"])
        activities.update(given)
        activities.update(answer)
        communities.add(int(record["community_id"]))
        if tuple(record.get("full_sequence", ())) != given + answer:
            invalid_sequences.append(record["qa_id"])
        query_lower = record["query"].lower()
        hits = [activity for activity in answer if activity.lower() in query_lower]
        if hits:
            leaked.append((record["qa_id"], hits))

    require(len(activities) == 25, f"Expected 25 decision activities, found {len(activities)}")
    require(communities == set(range(6)), f"Unexpected community IDs: {communities}")
    require(not invalid_sequences, f"full_sequence mismatch for QA IDs: {invalid_sequences}")
    require(not leaked, f"Ground-truth activity labels leaked into queries: {leaked}")

    csv_path = REPO_ROOT / "data" / "evaluation_instances.csv"
    with csv_path.open(encoding="utf-8", newline="") as file:
        csv_rows = list(csv.DictReader(file))
    require(len(csv_rows) == 180, f"evaluation_instances.csv has {len(csv_rows)} rows")
    require(
        {int(row["qa_id"]) for row in csv_rows} == set(ids),
        "evaluation_instances.csv QA IDs do not match the pickle archive",
    )
    record_by_id = {str(record["qa_id"]): record for record in records}
    for row in csv_rows:
        record = record_by_id[row["qa_id"]]
        expected = {
            "event_category": str(record["event_name"]),
            "community_id": str(record["community_id"]),
            "prefix": " -> ".join(record["given"]),
            "business_context_query": str(record["query"]),
            "ground_truth_suffix": " -> ".join(record["answer"]),
        }
        mismatches = {
            key: (row.get(key), value)
            for key, value in expected.items()
            if not qa_field_matches(key, row.get(key), value)
        }
        require(
            not mismatches,
            f"evaluation_instances.csv mismatch for qa_id={row['qa_id']}: {mismatches}",
        )
    return records


def check_transition_tables(records: list[dict]) -> None:
    decision_activities = {
        activity
        for record in records
        for activity in tuple(record["given"]) + tuple(record["answer"])
    }
    generation = load_module(
        "run_generation_check", REPO_ROOT / "src" / "experiment" / "run_generation.py"
    )

    tables = generation.load_transition_tables(REPO_ROOT / "data" / "transitions")
    require(set(tables) == set(range(6)), "Transition tables do not cover communities 0-5")
    for community_id, table in tables.items():
        sums: defaultdict[str, float] = defaultdict(float)
        for (source, target), probability in table.items():
            value = float(probability)
            require(0.0 <= value <= 1.0, f"Invalid probability in community {community_id}")
            sums[source] += value
        bad_sums = {source: total for source, total in sums.items() if abs(total - 1.0) > 1e-8}
        require(not bad_sums, f"Transition probabilities do not sum to 1: {bad_sums}")

        grouped = generation.group_transitions(table, decision_activities)
        surfaced = {target for values in grouped.values() for target, _ in values}
        require(
            surfaced.issubset(decision_activities | {"<END>"}),
            f"Non-decision activities surfaced in community {community_id}",
        )

    universe = generation.build_activity_universe(records)
    require(len(universe) == 25, "Generation script does not recover 25 activities")
    llm_candidates = generation.candidate_list_for_step(
        "llm-only", records[0]["given"][-1], {}, universe, 10
    )
    require(len(llm_candidates) == 26, "LLM-only must expose 25 activities plus <END>")
    require(llm_candidates[-1][0] == "<END>", "LLM-only candidate list lacks <END>")

    first = records[0]
    community = int(first["community_id"])
    grouped = generation.group_transitions(tables[community], set(universe))
    tpglr_candidates = generation.candidate_list_for_step(
        "tpglr", first["given"][-1], grouped, universe, 10
    )
    require(1 <= len(tpglr_candidates) <= 11, "Unexpected TPGLR candidate-list size")
    require(any(name == "<END>" for name, _ in tpglr_candidates), "TPGLR lacks <END>")


def check_generation_logic(records: list[dict]) -> None:
    generation = load_module(
        "run_generation_logic_check",
        REPO_ROOT / "src" / "experiment" / "run_generation.py",
    )
    metrics = load_module(
        "compute_metrics_logic_check",
        REPO_ROOT / "src" / "evaluate" / "compute_metrics.py",
    )

    sequence_cases = [
        ([], []),
        (["A"], ["A"]),
        (["A"], []),
        (["A", "B"], ["B", "A"]),
        (["A", "B", "C"], ["A", "C", "B"]),
        (["A", "A", "B"], ["A", "B", "A"]),
    ]
    for prediction, answer in sequence_cases:
        scored = generation.score_prediction(prediction, answer)
        require(
            scored["edit_dist"]
            == metrics.damerau_levenshtein_distance(prediction, answer),
            "Generation and evaluation edit-distance implementations disagree",
        )
        require(
            abs(scored["similarity"] - metrics.dl_similarity(prediction, answer))
            < 1e-12,
            "Generation and evaluation DL similarities disagree",
        )
        require(
            abs(scored["f1"] - metrics.f1_multiset(prediction, answer)) < 1e-12,
            "Generation and evaluation F1 implementations disagree",
        )
    require(
        metrics.damerau_levenshtein_distance(["A", "B"], ["B", "A"]) == 1,
        "Adjacent transposition is not counted as one edit",
    )

    require(
        generation.parse_final_event(
            "FINAL_EVENT: Change Price", ["Change Price", "<END>"]
        )
        == "Change Price",
        "FINAL_EVENT parser failed on an activity",
    )
    require(
        generation.parse_final_event("FINAL_EVENT: <END>", ["Change Price", "<END>"])
        == "<END>",
        "FINAL_EVENT parser failed on termination",
    )
    filtered = generation.filter_seen_candidates(
        [("A", 0.5), ("B", 0.4), ("<END>", 0.1)], ["A"]
    )
    require(
        filtered == [("B", 0.4), ("<END>", 0.1)],
        "Previously generated activities are not filtered correctly",
    )

    class FakeSelector:
        def __init__(self) -> None:
            self.responses = iter(["FINAL_EVENT: B", "FINAL_EVENT: <END>"])

        def call(self, prompt: str, max_tokens: int) -> str:
            require("[Available Next Events]" in prompt, "Prompt lacks candidate section")
            require(max_tokens > 0, "Invalid API token limit")
            return next(self.responses)

    demo_record = {
        "query": "Resolve the issue.",
        "given": ["A"],
        "answer": ["B"],
    }
    generated, trace = generation.generate_suffix(
        selector=FakeSelector(),
        method="tpglr",
        record=demo_record,
        grouped_transitions={
            "A": [("B", 0.7), ("C", 0.2), ("<END>", 0.1)],
            "B": [("<END>", 1.0)],
        },
        activity_universe=["A", "B", "C"],
        top_k=10,
        max_steps=5,
    )
    require(generated == ["B"], "Mock iterative generation produced an unexpected suffix")
    require(len(trace) == 2, "Mock iterative generation produced an unexpected trace")
    require(
        trace[0]["candidates"][0]["activity"] == "B"
        and trace[1]["selected_activity"] == "<END>",
        "Candidate trace does not record the presented candidates and termination",
    )

    ordered = sorted(records, key=lambda record: (record["event_name"], int(record["qa_id"])))
    args = SimpleNamespace(
        method="tpglr",
        temperature=0.0,
        top_k=10,
        qa=REPO_ROOT / "data" / "qa_dataset_final.pkl",
        transitions_dir=REPO_ROOT / "data" / "transitions",
    )
    config_two = generation.run_configuration(args, "test-model", 9, ordered[:2])
    config_three = generation.run_configuration(args, "test-model", 9, ordered[:3])
    require(
        config_two != config_three and len(config_two["selected_qa_ids"]) == 2,
        "Checkpoint configuration does not distinguish selected evaluation subsets",
    )
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "checkpoint.pkl"
        with checkpoint.open("wb") as file:
            pickle.dump(
                {
                    "config": config_two,
                    "results": [{"qa_id": ordered[0]["qa_id"], "error": "temporary"}],
                },
                file,
            )
        resumed = generation.load_checkpoint(checkpoint, config_two, resume=True)
        completed = {
            result["qa_id"]
            for result in resumed
            if "qa_id" in result and "generated" in result
        }
        require(
            ordered[0]["qa_id"] not in completed,
            "Failed checkpoint records would incorrectly be treated as complete",
        )
        try:
            generation.load_checkpoint(checkpoint, config_three, resume=True)
        except RuntimeError:
            pass
        else:
            raise CheckFailure("Mismatched checkpoint configuration was accepted")


def check_results() -> None:
    metrics = load_module(
        "compute_metrics_check", REPO_ROOT / "src" / "evaluate" / "compute_metrics.py"
    )
    report = metrics.compute_all(
        REPO_ROOT / "results" / "raw", REPO_ROOT / "data" / "qa_dataset_final.pkl"
    )
    for method, (expected_f1, expected_dl, expected_valid) in EXPECTED_ARCHIVE_ROUNDED.items():
        entry = report["methods"][method]
        overall = entry["overall"]
        require(entry["n_total"] == 180, f"{method}: expected 180 archived records")
        require(entry["n_valid"] == expected_valid, f"{method}: unexpected valid count")
        require(round(overall["f1"], 3) == expected_f1, f"{method}: unexpected F1")
        require(
            round(overall["dl_similarity"], 3) == expected_dl,
            f"{method}: unexpected DL similarity",
        )

    llm = report["methods"]["LLM-only"]
    require(llm["failed_qa_ids"] == ["10"], "Unexpected LLM-only failed QA IDs")
    vendor = llm["per_category"]["Vendor creates debit memo"]
    require(vendor is not None, "Missing LLM-only vendor-debit category")
    require(round(vendor["dl_similarity"], 3) == 0.717, "Unexpected archived category DL")

    json_path = REPO_ROOT / "results" / "metrics_from_archive.json"
    stored_report = json.loads(json_path.read_text(encoding="utf-8"))
    require(stored_report == report, "metrics_from_archive.json is stale or inconsistent")

    with (REPO_ROOT / "results" / "archived_predictions.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))
    exporter = load_module(
        "export_archived_results_check",
        REPO_ROOT / "src" / "evaluate" / "export_archived_results.py",
    )
    qid_to_event = metrics.load_qid_to_event(
        REPO_ROOT / "data" / "qa_dataset_final.pkl"
    )
    expected_rows = []
    for method, filename in metrics.METHOD_FILES.items():
        expected_rows.extend(
            exporter.load_rows(REPO_ROOT / "results" / "raw" / filename, method, qid_to_event)
        )
    expected_rows = [{key: str(value) for key, value in row.items()} for row in expected_rows]
    require(rows == expected_rows, "archived_predictions.csv is stale or inconsistent")
    require(len(rows) == 720, f"archived_predictions.csv has {len(rows)} rows")
    counts = Counter(row["method"] for row in rows)
    require(set(counts) == set(EXPECTED_ARCHIVE_ROUNDED), f"Unexpected CSV methods: {counts}")
    require(all(count == 180 for count in counts.values()), f"Unexpected CSV method counts: {counts}")
    error_rows = [row for row in rows if row["status"] == "error"]
    require(len(error_rows) == 1, "Expected one archived error row")
    require(
        error_rows[0]["method"] == "LLM-only" and error_rows[0]["qa_id"] == "10",
        f"Unexpected archived error row: {error_rows[0]}",
    )
    method_qids: defaultdict[str, set[str]] = defaultdict(set)
    for row in rows:
        require(row["qa_id"] not in method_qids[row["method"]], f"Duplicate CSV row: {row['method']} / {row['qa_id']}")
        method_qids[row["method"]].add(row["qa_id"])
    with (REPO_ROOT / "data" / "qa_dataset_final.pkl").open("rb") as file:
        qa_payload = pickle.load(file)
    qa_records = qa_payload["qa_dataset"]
    qa_records = list(qa_records.values()) if isinstance(qa_records, dict) else list(qa_records)
    expected_qids = {str(record["qa_id"]) for record in qa_records}
    for method, qids in method_qids.items():
        require(qids == expected_qids, f"{method}: archived CSV QA IDs are incomplete")


def check_source_hygiene() -> None:
    text_extensions = {".py", ".md", ".txt", ".cff", ".json", ".csv", ".yml", ".yaml", ".toml"}
    forbidden_patterns = {
        "personal workspace path": re.compile(r"/workspace/|/home/hojun|[A-Za-z]:\\\\Users\\\\"),
        "Anthropic secret": re.compile(r"sk-ant-[A-Za-z0-9_-]+"),
        "legacy final2 name": re.compile(r"final2", re.IGNORECASE),
    }
    findings = []
    for path in project_files(REPO_ROOT):
        if path.resolve() == Path(__file__).resolve():
            continue
        if not path.is_file() or path.suffix.lower() not in text_extensions:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pattern in forbidden_patterns.items():
            if pattern.search(text):
                findings.append(f"{label}: {path.relative_to(REPO_ROOT)}")
    require(not findings, f"Source hygiene issues: {findings}")

    python_files = list((REPO_ROOT / "src").rglob("*.py")) + [
        REPO_ROOT / "scripts" / "self_check.py"
    ]
    for path in python_files:
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")


def main() -> None:
    checks = [
        ("required files and cleanup", check_required_files),
        ("original framework figure", check_framework),
        ("README links and disclosures", check_readme_links),
        ("citation metadata", check_citation_metadata),
        ("evaluation data", check_qa_data),
    ]

    records: list[dict] | None = None
    passed = 0
    try:
        for name, function in checks:
            result = function()
            if name == "evaluation data":
                records = result
            print(f"[PASS] {name}")
            passed += 1

        require(records is not None, "Evaluation data check did not return records")
        check_transition_tables(records)
        print("[PASS] transition tables and candidate filtering")
        passed += 1

        check_generation_logic(records)
        print("[PASS] generation, metrics, and checkpoint logic")
        passed += 1

        check_results()
        print("[PASS] archived predictions and metrics")
        passed += 1

        check_source_hygiene()
        print("[PASS] source hygiene and Python syntax")
        passed += 1
    except Exception as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        raise SystemExit(1) from error

    print(f"\nAll {passed} repository checks passed.")


if __name__ == "__main__":
    main()
