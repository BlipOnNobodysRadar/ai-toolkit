"""Select transformer blocks for non-reentrant gradient checkpointing."""
from fractions import Fraction


def checkpoint_ratio(every_n):
    """Integer N selects every Nth block. A quoted K/N selects K of N."""
    if type(every_n) is int and every_n >= 1:
        return 1, every_n
    if isinstance(every_n, str):
        count, separator, period = every_n.partition("/")
        if separator and count.isdecimal() and period.isdecimal() and 0 < int(count) <= int(period):
            ratio = Fraction(int(count), int(period))
            return ratio.numerator, ratio.denominator
    raise ValueError("train.checkpoint_every_n must be a positive integer or a fraction 'K/N' with 0 < K <= N")


def checkpoint_block(index, ratio):
    count, period = ratio
    return (index * count) % period < count
