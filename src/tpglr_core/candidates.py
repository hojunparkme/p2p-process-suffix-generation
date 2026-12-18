"""Transition-based candidate construction, independent of LLM access."""
from __future__ import annotations
from collections import defaultdict
from typing import Sequence

DEFAULT_END_PROBABILITY = 0.01

def group_transitions(
    probability_table: dict,
    decision_activities: set[str],
) -> dict[str, list[tuple[str, float]]]:
    """Group P(b|a,c) by source while surfacing only the 25 decision activities.

    Transition probabilities were estimated from the full 42-activity log. At
    inference, candidate targets are restricted to the 25 human-initiated P2P
    activities used in the experiment, as described in the thesis.
    """
    grouped: defaultdict[str, list[tuple[str, float]]] = defaultdict(list)
    for (source, target), probability in probability_table.items():
        if target not in decision_activities and target != "<END>":
            continue
        grouped[source].append((target, float(probability)))
    for source in grouped:
        grouped[source].sort(key=lambda item: item[1], reverse=True)
    return dict(grouped)

def filter_seen_candidates(
    candidates: Sequence[tuple[str, float]], generated: Sequence[str]
) -> list[tuple[str, float]]:
    seen = set(generated)
    return [
        (name, probability)
        for name, probability in candidates
        if name == "<END>" or name not in seen
    ]

def candidate_list_for_step(
    method: str,
    current: str,
    grouped_transitions: dict[str, list[tuple[str, float]]],
    activity_universe: Sequence[str],
    top_k: int,
) -> list[tuple[str, float]]:
    if method == "llm-only":
        return [(activity, 1.0) for activity in activity_universe] + [("<END>", 1.0)]

    transitions = [
        (name, probability)
        for name, probability in grouped_transitions.get(current, [])
        if probability > 0.0
    ]
    candidates = transitions[:top_k]
    if not any(name == "<END>" for name, _ in candidates):
        candidates.append(("<END>", DEFAULT_END_PROBABILITY))
    return candidates
