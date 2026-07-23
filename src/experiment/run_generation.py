"""Run TPGLR or its LLM-only ablation on the released evaluation instances.

This portfolio-oriented script focuses on the inference stage of the thesis.
It reuses the community assignments and community-specific transition tables
precomputed during the study.

Examples
--------
Run TPGLR on three instances::

    python src/experiment/run_generation.py --method tpglr --limit 3

Run the controlled LLM-only ablation::

    python src/experiment/run_generation.py --method llm-only --limit 3

The LLM-only mode keeps the same query, prefix, system prompt, parsing logic,
and stopping rule, but exposes the full 25-activity evaluation vocabulary
instead of a transition-probability shortlist.
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QA_PATH = REPO_ROOT / "data" / "qa_dataset_final.pkl"
DEFAULT_TRANSITION_DIR = REPO_ROOT / "data" / "transitions"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_CHECKPOINT_DIR = DEFAULT_RESULTS_DIR / "checkpoints"

SYSTEM_PROMPT = """You are an expert in SAP Purchase-to-Pay (P2P) procurement processes.

Your task is to determine the next single event in a procurement process sequence to resolve a stated business issue.

Key principles:
1. UNDERSTAND THE ISSUE: Read the query carefully to identify exactly what problem needs to be resolved.
2. TRACK PROGRESS: The "Steps taken so far" shows what has already been done toward resolution. Do not redo these.
3. MINIMAL SEQUENCE: Only select events that directly contribute to resolving the stated issue. Do not add unnecessary steps.
4. PROCESS STEPS: Routine steps are valid only if they are necessary to reach resolution of the stated issue.
5. TERMINATION: Output <END> only when ALL of the following are true:
   - The specific issue stated in the query is fully resolved
   - The procurement case is financially closed (no open invoices, no pending records)
   - There are no remaining process steps needed to stabilize the case
   Resolving the immediate issue alone is NOT sufficient to terminate. Always verify the full case is closed before outputting <END>.

P2P domain knowledge:
- Do NOT assume a payment block exists unless the query explicitly states one is currently present. If the query says a payment block "had already been resolved" or "was removed earlier", it is no longer active.

At each step, ask yourself:
- What exactly is the issue in the query?
- Has that specific issue been fully resolved by the steps taken so far?
- Even if resolved, are there open invoices or pending financial records that still need to be handled?
- Only if both the issue is resolved AND the case is fully closed -> output <END>"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TPGLR or the controlled LLM-only ablation."
    )
    parser.add_argument("--method", choices=("tpglr", "llm-only"), default="tpglr")
    parser.add_argument("--qa", type=Path, default=DEFAULT_QA_PATH)
    parser.add_argument("--transitions-dir", type=Path, default=DEFAULT_TRANSITION_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--model", default=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N instances.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore an existing checkpoint.")
    return parser.parse_args()


def load_qa(path: Path) -> list[dict]:
    with path.open("rb") as file:
        payload = pickle.load(file)
    records = payload.get("qa_dataset", payload) if isinstance(payload, dict) else payload
    if isinstance(records, dict):
        records = list(records.values())
    return list(records)


def build_activity_universe(records: Sequence[dict]) -> list[str]:
    """Return the 25 human-initiated activities present in the evaluation data."""
    activities: set[str] = set()
    for record in records:
        activities.update(record["given"])
        activities.update(record["answer"])
    return sorted(activities)


def load_transition_tables(directory: Path, count: int = 6) -> dict[int, dict]:
    tables: dict[int, dict] = {}
    for community_id in range(count):
        path = directory / f"comm{community_id}_probabilities_final.pkl"
        with path.open("rb") as file:
            payload = pickle.load(file)
        tables[community_id] = payload["P_b_given_a_c"]
    return tables


def group_transitions(
    probability_table: dict,
    valid_activities: set[str],
) -> dict[str, list[tuple[str, float]]]:
    grouped: defaultdict[str, list[tuple[str, float]]] = defaultdict(list)
    for (source, target), probability in probability_table.items():
        if target not in valid_activities and target != "<END>":
            continue
        grouped[source].append((target, float(probability)))
    for source in grouped:
        grouped[source].sort(key=lambda item: item[1], reverse=True)
    return dict(grouped)


def parse_final_event(text: str, candidates: Sequence[str]) -> str | None:
    if not text:
        return None

    explicit = re.search(r"FINAL_EVENT\s*:\s*(.+)", text, re.IGNORECASE)
    if explicit:
        value = explicit.group(1).strip()
        value = re.sub(r"\s*\(\d+\.?\d*%\)", "", value).strip()
        value = re.sub(r"^\d+\.\s*", "", value).strip().strip("`\"'")
        if value in candidates:
            return value

    for candidate in sorted(candidates, key=len, reverse=True):
        if candidate != "<END>" and candidate in text:
            return candidate

    if "<END>" in text and "<END>" in candidates:
        return "<END>"
    return None


class ClaudeSelector:
    def __init__(self, model: str, temperature: float) -> None:
        try:
            from anthropic import Anthropic
            from dotenv import load_dotenv
        except ImportError as error:
            raise RuntimeError(
                "Missing core dependencies. Run: pip install -r requirements.txt"
            ) from error

        load_dotenv(REPO_ROOT / ".env")
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.input_tokens = 0
        self.output_tokens = 0

    def call(self, prompt: str, max_tokens: int) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=self.temperature,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        self.input_tokens += message.usage.input_tokens
        self.output_tokens += message.usage.output_tokens
        return message.content[0].text.strip()


def build_prompt(
    query: str,
    given: Sequence[str],
    generated: Sequence[str],
    candidates: Sequence[str],
) -> str:
    candidate_block = "\n".join(
        f"{index}. {name}" for index, name in enumerate(candidates, start=1)
    )
    given_text = " -> ".join(given)
    generated_text = " -> ".join(generated) if generated else "(none yet)"
    last_event = generated[-1] if generated else given[-1]

    return (
        "[Original Business Issue]\n"
        f"{query}\n\n"
        "[Given History - Events that occurred BEFORE your task began]\n"
        f"{given_text}\n\n"
        "[Steps You Have Already Chosen to Resolve the Issue]\n"
        f"{generated_text}\n\n"
        "[Current Position]\n"
        f"The last event was: \"{last_event}\"\n"
        f"You must decide what comes AFTER \"{last_event}\".\n\n"
        "[Self-Check Before Answering]\n"
        "1. What is the specific issue stated in [Original Business Issue]?\n"
        "2. Have the steps taken so far fully resolved that issue?\n"
        "3. Even if the issue is resolved, are there still open invoices or pending financial records?\n"
        "4. Only if BOTH the issue is resolved AND no open items remain -> FINAL_EVENT: <END>\n"
        "5. Otherwise -> select the single most necessary next event from the list below\n\n"
        "[Available Next Events]\n"
        f"{candidate_block}\n\n"
        "Output MUST start with:\n"
        "FINAL_EVENT: <Event Name or <END>>\n\n"
        "FINAL_EVENT: "
    )


def select_next_event(
    selector: ClaudeSelector,
    query: str,
    given: Sequence[str],
    generated: Sequence[str],
    candidates: list[tuple[str, float]],
) -> tuple[str, str, str]:
    seen = set(generated)
    filtered = [
        (name, probability)
        for name, probability in candidates
        if name == "<END>" or name not in seen
    ]
    if not filtered:
        return "<END>", "no_candidates", ""

    candidate_names = [name for name, _ in filtered]
    prompt = build_prompt(query, given, generated, candidate_names)
    raw = selector.call(prompt, max_tokens=200)
    selected = parse_final_event(raw, candidate_names)
    status = "ok"

    if selected not in candidate_names:
        candidate_block = "\n".join(
            f"{index}. {name}" for index, name in enumerate(candidate_names, start=1)
        )
        repair_prompt = (
            "Your response did not match the required format.\n"
            "Output ONLY this line:\n"
            "FINAL_EVENT: <Event Name>\n\n"
            "Must be EXACTLY one of:\n"
            f"{candidate_block}\n\n"
            f"Previous attempt: {raw}\n\n"
            "FINAL_EVENT: "
        )
        repaired = selector.call(repair_prompt, max_tokens=50)
        selected = parse_final_event(repaired, candidate_names)
        status = "repair"
        raw = repaired

    if selected not in candidate_names:
        selected = filtered[0][0]
        status = "fallback"

    return selected, status, raw


def candidate_list_for_step(
    method: str,
    current: str,
    grouped_transitions: dict[str, list[tuple[str, float]]],
    activity_universe: Sequence[str],
    top_k: int,
) -> list[tuple[str, float]]:
    if method == "llm-only":
        return [(activity, 1.0) for activity in activity_universe] + [("<END>", 1.0)]

    transitions = list(grouped_transitions.get(current, []))
    transitions = [(name, prob) for name, prob in transitions if prob > 0.0]
    candidates = transitions[:top_k]
    if not any(name == "<END>" for name, _ in candidates):
        candidates.append(("<END>", 0.01))
    return candidates


def generate_suffix(
    selector: ClaudeSelector,
    method: str,
    record: dict,
    grouped_transitions: dict[str, list[tuple[str, float]]],
    activity_universe: Sequence[str],
    top_k: int,
    max_steps: int,
) -> tuple[list[str], list[dict]]:
    generated: list[str] = []
    trace: list[dict] = []
    current = record["given"][-1]

    for step in range(1, max_steps + 1):
        candidates = candidate_list_for_step(
            method, current, grouped_transitions, activity_universe, top_k
        )
        selected, status, raw = select_next_event(
            selector,
            record["query"],
            record["given"],
            generated,
            candidates,
        )
        trace.append(
            {
                "step": step,
                "current_activity": current,
                "candidates": [
                    {"activity": name, "probability": probability}
                    for name, probability in candidates
                ],
                "selected_activity": selected,
                "parse_status": status,
                "raw_response": raw,
            }
        )

        if selected == "<END>":
            break
        generated.append(selected)
        current = selected

    return generated, trace


def damerau_levenshtein_distance(left: Sequence[str], right: Sequence[str]) -> int:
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


def score_prediction(prediction: Sequence[str], answer: Sequence[str]) -> dict[str, float | int]:
    edit_distance = damerau_levenshtein_distance(prediction, answer)
    denominator = max(len(prediction), len(answer))
    dl_similarity = 1 - edit_distance / denominator if denominator else 1.0

    prediction_counts = Counter(prediction)
    answer_counts = Counter(answer)
    overlap = sum((prediction_counts & answer_counts).values())
    precision = overlap / len(prediction) if prediction else 0.0
    recall = overlap / len(answer) if answer else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "similarity": dl_similarity,
        "edit_dist": edit_distance,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def save_pickle(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(payload, file)


def load_checkpoint(path: Path, resume: bool) -> list[dict]:
    if resume and path.exists():
        with path.open("rb") as file:
            return pickle.load(file)
    return []


def main() -> None:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1")

    output_path = args.output or (DEFAULT_RESULTS_DIR / f"{args.method}_rerun.pkl")
    checkpoint_path = args.checkpoint or (
        DEFAULT_CHECKPOINT_DIR / f"{args.method}_checkpoint.pkl"
    )

    all_records = load_qa(args.qa)
    activity_universe = build_activity_universe(all_records)
    if len(activity_universe) != 25:
        raise RuntimeError(
            f"Expected 25 evaluation activities, found {len(activity_universe)}."
        )
    records = all_records[: args.limit] if args.limit is not None else all_records

    transition_tables = load_transition_tables(args.transitions_dir)
    max_steps = max(len(record["answer"]) for record in records) + 2
    selector = ClaudeSelector(args.model, args.temperature)

    results = load_checkpoint(checkpoint_path, resume=not args.no_resume)
    completed = {result["qa_id"] for result in results if "qa_id" in result}

    for index, record in enumerate(records, start=1):
        if record["qa_id"] in completed:
            print(f"[{index}/{len(records)}] QA {record['qa_id']} - skipped")
            continue

        community_id = int(record["community_id"])
        grouped = group_transitions(
            transition_tables[community_id], set(activity_universe)
        )
        print(
            f"[{index}/{len(records)}] QA {record['qa_id']} | "
            f"{record['event_name']} | community {community_id} | {args.method}"
        )

        try:
            generated, trace = generate_suffix(
                selector=selector,
                method=args.method,
                record=record,
                grouped_transitions=grouped,
                activity_universe=activity_universe,
                top_k=args.top_k,
                max_steps=max_steps,
            )
            scores = score_prediction(generated, record["answer"])
            result = {
                "qa_id": record["qa_id"],
                "event": record["event_name"],
                "community": community_id,
                "community_source": "precomputed study assignment",
                "method": args.method,
                "query": record["query"],
                "given": record["given"],
                "answer": record["answer"],
                "generated": generated,
                "candidate_trace": trace,
                **scores,
            }
            print(
                f"  generated: {' -> '.join(generated) if generated else '(empty)'} | "
                f"F1={scores['f1']:.3f}, DL={scores['similarity']:.3f}"
            )
        except Exception as error:  # preserve the run and continue to the next case
            result = {
                "qa_id": record["qa_id"],
                "event": record["event_name"],
                "method": args.method,
                "error": str(error),
            }
            print(f"  error: {error}")

        results.append(result)
        save_pickle(checkpoint_path, results)

    payload = {
        "results": results,
        "method": args.method,
        "model": args.model,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "community_assignments": "precomputed during the study",
        "token_usage": {
            "input": selector.input_tokens,
            "output": selector.output_tokens,
        },
    }
    save_pickle(output_path, payload)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
