import math
import random

import pytest
from opendice import Die, d, ndm, parse, advantage, disadvantage, fortune, misfortune, roll


class TestConstruction:
    def test_uniform(self):
        die = d(6)
        assert repr(die) == "d6"

    def test_sum_of(self):
        die = ndm(3, 6)
        assert repr(die) == "3d6"
        assert die.min_val() == 3
        assert die.max_val() == 18

    def test_custom_from_list(self):
        die = Die([-1, 0, 1])
        assert die.min_val() == -1
        assert die.max_val() == 1

    def test_custom_from_dict(self):
        die = Die({1: 1, 2: 2, 3: 1})
        assert die.prob(2) == 0.5

    def test_d1(self):
        die = d(1)
        assert die.mean() == 1.0
        assert die.stddev() == 0.0
        assert die.prob(1) == 1.0


class TestStatistics:
    def test_mean_d6(self):
        assert d(6).mean() == 3.5

    def test_mean_3d6(self):
        assert ndm(3, 6).mean() == 10.5

    def test_stddev_d6(self):
        assert math.isclose(d(6).stddev(), math.sqrt(35/12))

    def test_pool_sum(self):
        die = ndm(3, 6)
        total_p = sum(die.probabilities().values())
        assert math.isclose(total_p, 1.0)

    def test_probabilities_sum_to_one(self):
        die = d(20).advantage()
        total = sum(die.probabilities().values())
        assert math.isclose(total, 1.0)

    def test_advantage_d20_mean(self):
        assert math.isclose(d(20).advantage().mean(), 13.825)

    def test_disadvantage_d20_mean(self):
        assert math.isclose(d(20).disadvantage().mean(), 7.175)

    def test_advantage_prob_20(self):
        # P(max=20 for 2d20) = (2*20-1)/400 = 39/400
        assert math.isclose(d(20).advantage().prob(20), 39/400)


class TestArithmetic:
    def test_add_dice(self):
        roll = d(12) + d(20)
        assert roll.min_val() == 2
        assert roll.max_val() == 32

    def test_add_scalar(self):
        roll = d(6) + 4
        assert roll.min_val() == 5
        assert roll.max_val() == 10

    def test_radd_scalar(self):
        roll = 4 + d(6)
        assert roll.mean() == 7.5

    def test_sub_scalar(self):
        roll = d(6) - 1
        assert roll.min_val() == 0

    def test_rsub_scalar(self):
        roll = 10 - d(6)
        assert roll.min_val() == 4

    def test_mul_scalar(self):
        roll = d(6) * 2
        assert roll.min_val() == 2
        assert roll.max_val() == 12
        assert math.isclose(roll.mean(), 7.0)

    def test_floor_div(self):
        roll = d(6) // 2
        possible = set(roll.probabilities().keys())
        assert possible == {0, 1, 2, 3}

    def test_pow(self):
        d2 = d(2)
        roll = d2 ** 2
        assert roll.min_val() == 1
        assert roll.max_val() == 4

    def test_neg(self):
        roll = -d(6)
        assert roll.min_val() == -6
        assert roll.max_val() == -1


class TestComparison:
    def test_eq_die(self):
        roll = d(6) == 3
        assert roll.min_val() == 0
        assert roll.max_val() == 1
        assert roll.prob(1) == 1/6

    def test_gt_scalar(self):
        roll = d(6) > 3
        assert roll.prob(1) == 0.5

    def test_le_scalar(self):
        roll = d(6) <= 3
        assert roll.prob(1) == 0.5


class TestBoolean:
    def test_and(self):
        d2 = d(2)
        roll = (d2 == 2) & (d2 == 1)
        assert roll.prob(0) == 0.75

    def test_or(self):
        d2 = d(2)
        roll = (d2 == 2) | (d2 == 1)
        assert roll.prob(1) == 0.75

    def test_invert(self):
        roll = ~(d(6) > 3)
        assert roll.prob(1) == 0.5  # same as d6 <= 3


class TestAdvantageAPI:
    def test_advantage_method(self):
        assert repr(d(20).advantage()) == "d20 with advantage"

    def test_disadvantage_method(self):
        assert repr(d(20).disadvantage()) == "d20 with disadvantage"

    def test_fortune_method(self):
        assert d(20).fortune().mean() == d(20).advantage().mean()

    def test_misfortune_method(self):
        assert d(20).misfortune().mean() == d(20).disadvantage().mean()

    def test_advantage_function(self):
        assert advantage(d(20)).mean() == d(20).advantage().mean()

    def test_disadvantage_function(self):
        assert disadvantage(d(20)).mean() == d(20).disadvantage().mean()

    def test_fortune_function(self):
        assert fortune(d(20)).mean() == d(20).advantage().mean()

    def test_misfortune_function(self):
        assert misfortune(d(20)).mean() == d(20).disadvantage().mean()


class TestAdvantageCorrectness:
    def test_advantage_d20_distribution(self):
        die = d(20).advantage()
        probs = die.probabilities()
        # P(max = k for 2d20) = (2k-1) / 400
        for k in range(1, 21):
            expected = (2*k - 1) / 400
            assert math.isclose(probs[k], expected), f"P(max={k}) mismatch"

    def test_disadvantage_d20_distribution(self):
        die = d(20).disadvantage()
        probs = die.probabilities()
        # P(min = k for 2d20) = (41-2k) / 400
        for k in range(1, 21):
            expected = (41 - 2*k) / 400
            assert math.isclose(probs[k], expected), f"P(min={k}) mismatch"


class TestParser:
    def test_parse_d6(self):
        die = parse("d6")
        assert die.mean() == 3.5

    def test_parse_3d6(self):
        die = parse("3d6")
        assert die.mean() == 10.5
        assert repr(die) == "3d6"

    def test_parse_simple_add(self):
        die = parse("1d12+1d20+4")
        assert die.mean() == 21.0
        assert repr(die) == "d12 + d20 + 4"

    def test_parse_with_parens(self):
        die = parse("(2d6+3)*2")
        assert die.min_val() == 10
        assert die.max_val() == 30
        assert math.isclose(die.mean(), 20.0)

    def test_parse_custom_die(self):
        die = parse("d{-1,0,1}")
        assert die.mean() == 0.0
        assert die.min_val() == -1
        assert die.max_val() == 1

    def test_parse_custom_range(self):
        die = parse("d{-1..1}")
        assert die.mean() == 0.0
        assert die.prob(0) == 1/3

    def test_parse_advantage(self):
        with pytest.raises(SyntaxError):
            parse("d20 advantage")

    def test_parse_subtraction(self):
        die = parse("d20 - 5")
        assert die.min_val() == -4

    def test_parse_comparison(self):
        die = parse("d20 > 10")
        assert die.prob(1) == 0.5


class TestLazyEval:
    def test_lazy_no_cache_on_creation(self):
        die = d(6) + d(6)
        assert not hasattr(die, '_cache')

    def test_cache_after_eval(self):
        die = d(6) + d(6)
        _ = die.mean()
        assert hasattr(die, '_cache')


class TestRoll:
    def test_roll_within_range(self):
        for _ in range(1000):
            result = d(20).roll()
            assert 1 <= result <= 20

    def test_roll_deterministic_with_rng(self):
        rng1, rng2 = random.Random(7), random.Random(7)
        s1 = [d(20).roll(rng1) for _ in range(20)]
        s2 = [d(20).roll(rng2) for _ in range(20)]
        assert s1 == s2

    def test_roll_distribution_roughly_matches(self):
        rng = random.Random(123)
        rolls = [d(6).roll(rng) for _ in range(6000)]
        # Expected 1000/side; allow generous tolerance to avoid flakes.
        for face in range(1, 7):
            assert 700 <= rolls.count(face) <= 1300

    def test_module_roll_helper(self):
        rng = random.Random(5)
        assert 1 <= roll(d(6), rng) <= 6

    def test_roll_custom_die(self):
        rng = random.Random(1)
        die = Die([-1, 0, 1])
        assert all(result in (-1, 0, 1) for result in (die.roll(rng) for _ in range(100)))
