"""Common sequence and multiset metrics for generation and archive evaluation."""
from __future__ import annotations
from collections import Counter
from typing import Sequence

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
