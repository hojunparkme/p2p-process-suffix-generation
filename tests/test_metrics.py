import pytest
from tpglr_core.metrics import damerau_levenshtein_distance, dl_similarity, f1_multiset
from experiment.run_generation import score_prediction


@pytest.mark.parametrize("prediction,answer,distance", [([], [], 0), (["A"], [], 1), (["A", "B"], ["B", "A"], 1), (["A", "A"], ["A"], 1)])
def test_distance(prediction, answer, distance):
    assert damerau_levenshtein_distance(prediction, answer) == distance
    score = score_prediction(prediction, answer)
    assert score["similarity"] == pytest.approx(dl_similarity(prediction, answer))
    assert score["f1"] == pytest.approx(f1_multiset(prediction, answer))


def test_multiset_counts_duplicates():
    assert f1_multiset(["A", "A"], ["A"]) == pytest.approx(2/3)
