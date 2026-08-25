import pytest
from opendice import parse, d, ndm, Die

CASES = [
    # 1. Simple die
    ("d6", d(6)),
    # 2. Dice pool
    ("3d6", ndm(3, 6)),
    # 2b. Pool via scalar multiplication (triangular)
    ("3d8", 3 * d(8)),
    # 3. Addition
    ("d8+d12", d(8) + d(12)),
    # 4. Pool with scalar
    ("2d6+3", ndm(2, 6) + 3),
    # 5. Scalar * die (triangular)
    ("2*d6", 2 * d(6)),
    # 6. Die * scalar (triangular)
    ("d6*2", d(6) * 2),
    # 7. Subtraction
    ("d20-5", d(20) - 5),
    # 8. Greater than
    ("d20>10", d(20) > 10),
    # 9. Equality
    ("d6=6", d(6) == 6),
    # 10. Multi-term expression
    ("1d12+1d20+4", d(12) + d(20) + 4),
    # 11. Mixed pools and modifiers
    ("2d8+1d6+5", ndm(2, 8) + d(6) + 5),
    # 12. Subtraction of dice
    ("2d6-1d6", ndm(2, 6) - d(6)),
    # 13. Negation
    ("-d6", -d(6)),
    # 14. Parenthesized expression with multiplication
    ("(2d6+3)*2", (ndm(2, 6) + 3) * 2),
    # 15. Die × die (Cartesian product)
    ("d6*d6", d(6) * d(6)),
    # 16. Custom die from list
    ("d{-1,0,1}", Die([-1, 0, 1])),
    # 17. Custom die from range
    ("d{-2..2}", Die(list(range(-2, 3)))),
    # 18. Less than or equal
    ("d6<=3", d(6) <= 3),
    # 19. Not equal
    ("d6!=6", d(6) != 6),
    # 20. Scalar on left of subtraction
    ("10-d6", 10 - d(6)),
    # 21. Greater or equal
    ("d20>=10", d(20) >= 10),
    # 22. Single-sided die
    ("d1", d(1)),
    # 23. Pool of single-sided dice
    ("3d1", ndm(3, 1)),
    # 24. Exponentiation
    ("d2^2", d(2) ** 2),
    # 25. Unary not with comparison
    ("!d6>3", ~d(6) > 3),
]


@pytest.mark.parametrize("expr,expected", CASES, ids=[c[0] for c in CASES])
def test_parse_matches_programmatic(expr, expected):
    parsed = parse(expr)
    assert parsed.probabilities() == expected.probabilities(), (
        f"Probability distribution mismatch for {expr!r}\n"
        f"  parsed:      {sorted(parsed.probabilities().items())}\n"
        f"  programmatic: {sorted(expected.probabilities().items())}"
    )
    assert parsed.mean() == expected.mean(), (
        f"Mean mismatch for {expr!r}: {parsed.mean()} != {expected.mean()}"
    )
