from tpglr_core.candidates import group_transitions, candidate_list_for_step, filter_seen_candidates


def test_grouping_filters_and_orders():
    table = {("A", "B"): .2, ("A", "C"): .7, ("A", "X"): .9, ("A", "<END>"): .1}
    assert group_transitions(table, {"B", "C"}) == {"A": [("C", .7), ("B", .2), ("<END>", .1)]}


def test_top_k_positive_and_end():
    grouped = {"A": [("B", .7), ("C", .2), ("D", 0.)]}
    assert candidate_list_for_step("tpglr", "A", grouped, [], 1) == [("B", .7), ("<END>", .01)]
    assert candidate_list_for_step("tpglr", "A", grouped, [], 10) == [("B", .7), ("C", .2), ("<END>", .01)]


def test_unknown_source_can_terminate():
    assert candidate_list_for_step("tpglr", "missing", {}, [], 10) == [("<END>", .01)]


def test_llm_only_and_seen_filter():
    assert candidate_list_for_step("llm-only", "A", {}, ["A", "B"], 1) == [("A", 1.), ("B", 1.), ("<END>", 1.)]
    assert filter_seen_candidates([("A", .8), ("B", .1), ("<END>", .1)], ["A", "<END>"]) == [("B", .1), ("<END>", .1)]
