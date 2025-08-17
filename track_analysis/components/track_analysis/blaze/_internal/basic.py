from track_analysis.components.track_analysis.blaze._internal.profiling.config import blaze_kernel


@blaze_kernel(fastmath=True, cache=True, inline="always")
def value_ensure_odd_increment_if_even(value: int) -> int:
    return value if (value % 2 == 1) else (value + 1)
