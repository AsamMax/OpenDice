from opendice.die import Die
from opendice.parser import parse


def d(sides):
    return Die.uniform(sides)


def ndm(n, sides):
    return Die.sum_of(n, sides)


def advantage(die):
    return die.advantage()


def disadvantage(die):
    return die.disadvantage()


def fortune(die):
    return die.fortune()


def misfortune(die):
    return die.misfortune()


__all__ = [
    'Die', 'parse', 'd', 'ndm',
    'advantage', 'disadvantage', 'fortune', 'misfortune',
]
