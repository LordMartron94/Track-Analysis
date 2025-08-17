import numpy as np

from track_analysis.components.track_analysis.blaze._internal.math import power_of_two_floor_or_zero
from track_analysis.components.track_analysis.blaze._internal.profiling.config import blaze_kernel


@blaze_kernel(inline='always', fastmath=True)
def fenwick_tree_update(tree: np.ndarray, index: int, delta: int) -> None:
    index += 1
    while index < tree.shape[0]:
        tree[index] += delta
        index += index & (-index)

@blaze_kernel(inline='always', fastmath=True)
def fenwick_tree_select_index_by_prefix_sum(fenwick_tree: np.ndarray, target_prefix_sum: int) -> int:
    tree_length = fenwick_tree.shape[0]
    max_valid_index = tree_length - 1
    if max_valid_index <= 0:
        return 0  # empty tree: sentinel

    step_size = power_of_two_floor_or_zero(max_valid_index)
    index_before_lower_bound = 0

    while step_size > 0:
        candidate_index = index_before_lower_bound + step_size
        if candidate_index < tree_length and fenwick_tree[candidate_index] < target_prefix_sum:
            target_prefix_sum -= fenwick_tree[candidate_index]
            index_before_lower_bound = candidate_index
        step_size >>= 1

    # lower_bound position (1-based Fenwick index)
    return index_before_lower_bound + 1
