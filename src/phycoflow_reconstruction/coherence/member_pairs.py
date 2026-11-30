"""Shared member-pair indexing; callers retain their norm and reduction order."""


def member_pair_indices(count: int):
    """Yield unordered member pairs in the historical left-major sum order."""
    for left in range(count):
        for right in range(left + 1, count):
            yield left, right


def member_pair_denominator(count: int, *, empirical: bool = False) -> int:
    """Fair U or empirical V divisor; paired J1 callers omit separation."""
    return count * (count if empirical else count - 1)
