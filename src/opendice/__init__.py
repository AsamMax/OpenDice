"""OpenDice — exact dice-probability calculations, inspired by AnyDice.

A ``Die`` represents an exact probability distribution over integer
outcomes. Dice compose freely with arithmetic, comparison, and boolean
operators; every operation builds a lazy expression tree that preserves
which dice are involved. Distributions are only evaluated — exactly,
using integer weights — when statistics are requested.

Example:
    >>> from opendice import parse, d, ndm, Die
    >>> roll = parse("1d12+1d20+4")
    >>> roll.mean()
    21.0
    >>> roll.prob(21)
    0.05
    >>> d(20).advantage().mean()
    13.825
"""

from opendice.die import Die
from opendice.parser import parse


def d(sides):
    """Create a single uniform die with faces ``1..sides``.

    Args:
        sides: Number of faces on the die. Must be at least 1.

    Returns:
        A uniform ``Die`` rolling each face from 1 to *sides* with equal
        probability.

    Example:
        >>> d(6).mean()
        3.5
    """
    return Die.uniform(sides)


def ndm(n, sides):
    """Create the sum of *n* independent *sides*-sided dice (e.g. 3d6).

    Args:
        n: Number of dice to roll. Must be at least 1.
        sides: Number of faces per die. Must be at least 1.

    Returns:
        A ``Die`` whose distribution is the convolution of *n* uniform
        dice — identical to ``parse(f"{n}d{sides}")``.

    Example:
        >>> ndm(2, 6).prob(7)
        0.16666666666666666
    """
    return Die.sum_of(n, sides)


def advantage(die):
    """Roll *die* twice and keep the higher result (D&D "advantage").

    Equivalent to ``die.advantage()``. Pathfinder 2e calls this
    *fortune* — see :func:`fortune`.

    Args:
        die: The die to roll twice.

    Returns:
        A new ``Die`` representing ``max(roll1, roll2)``.
    """
    return die.advantage()


def disadvantage(die):
    """Roll *die* twice and keep the lower result (D&D "disadvantage").

    Equivalent to ``die.disadvantage()``. Pathfinder 2e calls this
    *misfortune* — see :func:`misfortune`.

    Args:
        die: The die to roll twice.

    Returns:
        A new ``Die`` representing ``min(roll1, roll2)``.
    """
    return die.disadvantage()


def fortune(die):
    """Pathfinder 2e name for :func:`advantage`.

    Rolls *die* twice, keeping the higher result.

    Args:
        die: The die to roll twice.

    Returns:
        A new ``Die`` representing the better of two independent rolls.
    """
    return die.fortune()


def misfortune(die):
    """Pathfinder 2e name for :func:`disadvantage`.

    Rolls *die* twice, keeping the lower result.

    Args:
        die: The die to roll twice.

    Returns:
        A new ``Die`` representing the worse of two independent rolls.
    """
    return die.misfortune()


def roll(die, rng=None):
    """Simulate rolling *die* once.

    Convenience wrapper around :meth:`Die.roll`. Draws a single outcome
    sampled from *die*'s distribution.

    Args:
        die: The die to roll.
        rng: Optional ``random.Random`` for reproducible sampling.

    Returns:
        An integer outcome of the die.

    Example:
        >>> roll(d(6)) in range(1, 7)
        True
    """
    return die.roll(rng=rng)


__all__ = [
    'Die', 'parse', 'd', 'ndm',
    'advantage', 'disadvantage', 'fortune', 'misfortune', 'roll',
]
