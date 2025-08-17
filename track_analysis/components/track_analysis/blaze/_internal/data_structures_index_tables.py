import numpy as np

from track_analysis.components.track_analysis.blaze._internal.profiling.config import blaze_kernel


@blaze_kernel(cache=True, fastmath=True)
def reflection_index_lookup_table_build(source_length: int, padding_width: int) -> np.ndarray[int]:
    padded_length = source_length + 2 * padding_width
    lookup_table = np.empty(padded_length, dtype=np.int64)

    if source_length <= 1:
        for output_position in range(padded_length):
            lookup_table[output_position] = 0
        return lookup_table

    reflection_period_length = 2 * source_length

    for output_position in range(padded_length):
        relative_index = output_position - padding_width
        position_in_reflection_period = relative_index % reflection_period_length

        if position_in_reflection_period >= source_length:
            lookup_table[output_position] = reflection_period_length - 1 - position_in_reflection_period
        else:
            lookup_table[output_position] = position_in_reflection_period

    return lookup_table
