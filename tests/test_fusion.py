from tgsearch.fusion import dedup, rank_by_hits, rrf


def test_rrf_rewards_items_ranked_well_in_both_lists():
    assert rrf([[1, 2, 3], [3, 1, 4]]) == [1, 3, 2, 4]


def test_rank_by_hits_prefers_units_with_more_and_better_hits():
    members_of = {10: [1], 11: [1, 2], 12: [2]}
    assert rank_by_hits([10, 11, 12], members_of) == [1, 2]


def test_dedup_drops_units_mostly_repeating_shown_messages():
    members = {1: {1, 2, 3, 4}, 2: {3, 4, 5, 6}, 3: {4, 5, 6, 7}, 4: {9}}
    assert dedup([1, 2, 3, 4], members) == [1, 3, 4]
