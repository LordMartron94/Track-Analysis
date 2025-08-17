from track_analysis.components.track_analysis.blaze._internal.profiling.config import blaze_kernel


@blaze_kernel(inline='always', fastmath=True)
def power_of_two_floor_or_zero(number: int) -> int:
    if number <= 0:
        return 0

    number |= number >> 1
    number |= number >> 2
    number |= number >> 4
    number |= number >> 8
    number |= number >> 16
    number |= number >> 32

    return (number + 1) >> 1
