"""Core primitives: exact probability distributions and lazy expression trees.

A distribution is represented internally as a mapping of integer outcome to
integer weight (the number of equally likely ways that outcome can occur).
Using exact integers throughout avoids floating-point drift in probabilities.

Operations never evaluate immediately. Instead they build an expression tree
(:class:`_Expr` nodes) that remembers which dice were combined and how; the
tree is flattened into a concrete distribution only when a statistic such as
:meth:`Die.mean` is first requested, and the result is cached.
"""

import math
import operator
import random


def _cartesian(op, dist_a, dist_b):
    """Combine two distributions by applying *op* to every pair of outcomes.

    The weight of each resulting outcome is the product of the contributing
    weights, summed across all pairs that produce the same value.
    """
    result = {}
    for v1, w1 in dist_a.items():
        for v2, w2 in dist_b.items():
            v = op(v1, v2)
            result[v] = result.get(v, 0) + w1 * w2
    return result


def _convolve_sum(dist, n):
    """Return the distribution of the sum of *n* independent copies of *dist*.

    This is repeated discrete convolution: the result of adding *n*
    independent random variables that each follow *dist*.
    """
    if n == 1:
        return dict(dist)
    current = dict(dist)
    for _ in range(n - 1):
        nxt = {}
        for v1, w1 in current.items():
            for v2, w2 in dist.items():
                s = v1 + v2
                nxt[s] = nxt.get(s, 0) + w1 * w2
        current = nxt
    return current


_BINARY_FUNCS = {
    '+': operator.add,
    '-': operator.sub,
    '*': operator.mul,
    '//': operator.floordiv,
    '^': operator.pow,
    '=': lambda a, b: int(a == b),
    '!=': lambda a, b: int(a != b),
    '<': lambda a, b: int(a < b),
    '>': lambda a, b: int(a > b),
    '<=': lambda a, b: int(a <= b),
    '>=': lambda a, b: int(a >= b),
    '&': lambda a, b: int(a and b),
    '|': lambda a, b: int(a or b),
}

_UNARY_FUNCS = {
    '-': operator.neg,
    '+': operator.pos,
    '!': lambda a: int(not a),
}


class _Expr:
    """Base class for lazy expression-tree nodes."""

    def eval(self):
        raise NotImplementedError

    def __repr__(self):
        raise NotImplementedError


class _RollExpr(_Expr):
    """N uniform dice with faces 1..sides, summed (e.g. ``3d6``)."""

    def __init__(self, n, sides):
        self.n = n
        self.sides = sides

    def eval(self):
        uniform = {i: 1 for i in range(1, self.sides + 1)}
        return _convolve_sum(uniform, self.n)

    def __repr__(self):
        if self.n == 1:
            return f"d{self.sides}"
        return f"{self.n}d{self.sides}"


class _LiteralExpr(_Expr):
    """A fixed distribution supplied by the user (custom dice)."""

    def __init__(self, outcomes):
        self.outcomes = dict(outcomes)

    def eval(self):
        return dict(self.outcomes)

    def __repr__(self):
        keys = sorted(self.outcomes)
        return "d{" + ", ".join(str(k) for k in keys) + "}"


class _ScalarExpr(_Expr):
    """A constant number treated as a die that always rolls one value."""

    def __init__(self, value):
        self.value = value

    def eval(self):
        return {self.value: 1}

    def __repr__(self):
        return str(self.value)


class _BinaryExpr(_Expr):
    """Any binary operation combining two sub-expressions."""

    def __init__(self, op, left, right):
        self.op = op
        self.left = left
        self.right = right
        self._func = _BINARY_FUNCS[op]

    def eval(self):
        return _cartesian(self._func, self.left._eval(), self.right._eval())

    def __repr__(self):
        return f"{self.left._expr} {self.op} {self.right._expr}"


class _UnaryExpr(_Expr):
    """A unary operation applied to every outcome of a sub-expression."""

    def __init__(self, op, operand):
        self.op = op
        self.operand = operand
        self._func = _UNARY_FUNCS[op]

    def eval(self):
        dist = self.operand._eval()
        return {self._func(v): w for v, w in dist.items()}

    def __repr__(self):
        return f"{self.op}{self.operand._expr}"


class _RepeatExpr(_Expr):
    """The sum of *count* independent rolls of the same die expression.

    Produced by ``int * Die`` so that ``2 * d(6)`` behaves like ``parse("2d6")``
    rather than scaling each face by 2.
    """

    def __init__(self, count, operand):
        self.count = count
        self.operand = operand

    def eval(self):
        dist = self.operand._eval()
        return _convolve_sum(dist, self.count)

    def __repr__(self):
        return f"{self.count} * {self.operand._expr}"


class _AdvantageExpr(_Expr):
    """The max ('highest') or min ('lowest') of two independent rolls.

    Computed analytically from the CDF instead of brute-forcing all
    ``W**2`` roll combinations:

        P(max = v) ∝ w_v · (F(v) + F(v-1))
        P(min = v) ∝ w_v · (2W - F(v-1) - F(v))

    where *w_v* is the weight of outcome *v*, *F(x)* the cumulative weight
    up to *x*, and *W* the total weight.
    """

    def __init__(self, kind, operand):
        self.kind = kind
        self.operand = operand

    def eval(self):
        dist = self.operand._eval()
        values = sorted(dist)
        W = sum(dist.values())

        cdf = {}
        running = 0
        for v in values:
            running += dist[v]
            cdf[v] = running

        result = {}
        for i, v in enumerate(values):
            w = dist[v]
            fv = cdf[v]
            fprev = cdf[values[i - 1]] if i > 0 else 0
            if self.kind == 'highest':
                weight = w * (fv + fprev)
            else:
                weight = w * (2 * W - fprev - fv)
            if weight:
                result[v] = weight
        return result

    def __repr__(self):
        suffix = "advantage" if self.kind == "highest" else "disadvantage"
        return f"{self.operand._expr} with {suffix}"


class Die:
    """An exact probability distribution over integer outcomes.

    A :class:`Die` is immutable and lazily evaluated. Operators do not
    compute anything immediately; they build an internal expression tree
    that preserves which dice were involved (visible via ``repr``). The
    full distribution is calculated exactly — with integer weights, no
    floating-point sampling — on first use and then cached.

    Comparisons (``==``, ``<``, …) and booleans (``&``, ``|``, ``~``)
    also return dice: the comparison is applied to every possible pair of
    outcomes, yielding a die over 0/1 results. Because of this AnyDice-style
    semantics, ``Die`` deliberately does not implement Python object
    equality and is therefore unhashable.

    Custom dice are created directly::

        Die([-1, 0, 1])          # fudge-style die, one face per entry
        Die({1: 1, 2: 2, 3: 1})  # weighted: face 2 twice as likely

    Standard dice come from the factories::

        d(6)        # one six-sided die      -> Die.uniform(6)
        ndm(3, 6)   # sum of three d6 ("3d6") -> Die.sum_of(3, 6)
    """

    def __init__(self, outcomes=None):
        """Build a custom die from explicit outcomes.

        Args:
            outcomes: Either a list of face values (each occurrence adds
                one unit of weight, so ``[1, 1, 2]`` makes face 1 twice as
                likely as face 2), or a dict mapping outcome values to
                positive integer weights. Non-positive weights are ignored.

        Raises:
            TypeError: If called without arguments or with any type other
                than list or dict. Use :meth:`uniform` / :meth:`sum_of`
                (or the module-level :func:`d` / :func:`ndm`) for standard
                dice.

        Example:
            >>> Die([-1, 0, 1]).mean()
            0.0
        """
        if outcomes is None:
            raise TypeError(
                "Die() requires outcomes: pass a list of face values "
                "(e.g. Die([1, 2, 3])) or a dict of value -> weight "
                "(e.g. Die({1: 1, 2: 2})). Use d(sides) or ndm(n, sides) "
                "for standard dice."
            )
        if isinstance(outcomes, dict):
            dist = {v: w for v, w in outcomes.items() if w > 0}
            self._expr = _LiteralExpr(dist)
        elif isinstance(outcomes, list):
            dist = {}
            for v in outcomes:
                dist[v] = dist.get(v, 0) + 1
            self._expr = _LiteralExpr(dist)
        else:
            raise TypeError(
                "Die() expects a dict or list of outcomes"
            )

    @classmethod
    def _from_expr(cls, expr):
        """Wrap an expression node into a Die (internal constructor)."""
        die = object.__new__(cls)
        die._expr = expr
        return die

    @staticmethod
    def uniform(sides):
        """Create a single die with equally likely faces ``1..sides``.

        Args:
            sides: Number of faces. Must be at least 1.

        Returns:
            The uniform die (e.g. ``d6``).

        Raises:
            ValueError: If *sides* is less than 1.
        """
        if sides < 1:
            raise ValueError("Die must have at least 1 side")
        return Die._from_expr(_RollExpr(1, sides))

    @staticmethod
    def sum_of(n, sides):
        """Create the sum of *n* independent *sides*-sided dice.

        Args:
            n: Number of dice rolled together. Must be at least 1.
            sides: Number of faces per die. Must be at least 1.

        Returns:
            The summed pool (e.g. ``ndm(3, 6)`` is "3d6").

        Raises:
            ValueError: If *n* or *sides* is less than 1.
        """
        if n < 1:
            raise ValueError("Number of dice must be at least 1")
        if sides < 1:
            raise ValueError("Die must have at least 1 side")
        return Die._from_expr(_RollExpr(n, sides))

    @classmethod
    def _scalar(cls, value):
        """Wrap an int as a constant-valued Die (internal)."""
        return cls._from_expr(_ScalarExpr(value))

    def _eval(self):
        """Evaluate (or fetch cached) outcome->weight map for this die."""
        try:
            return self._cache
        except AttributeError:
            self._cache = self._expr.eval()
            return self._cache

    def _check_scalar(self, other):
        """Convert *other* to a scalar Die if it is an int, else None."""
        if isinstance(other, int):
            return Die._from_expr(_ScalarExpr(other))
        return None

    def _make_binary(self, op, other):
        """Build a binary expression between self and Die/int *other*."""
        if isinstance(other, Die):
            return Die._from_expr(_BinaryExpr(op, self, other))
        s = self._check_scalar(other)
        if s is not None:
            return Die._from_expr(_BinaryExpr(op, self, s))
        return NotImplemented

    def _make_unary(self, op):
        """Build a unary expression over self."""
        return Die._from_expr(_UnaryExpr(op, self))

    def __add__(self, other):
        """Sum of two independent rolls (die + die, or die + constant).

        Example:
            >>> (Die.uniform(6) + 4).min_val()
            5
        """
        return self._make_binary('+', other)

    def __radd__(self, other):
        """Reflected addition: ``constant + die``."""
        if isinstance(other, int):
            return Die._from_expr(_BinaryExpr('+', Die._from_expr(_ScalarExpr(other)), self))
        return NotImplemented

    def __sub__(self, other):
        """Difference of two independent rolls (die - die/constant)."""
        return self._make_binary('-', other)

    def __rsub__(self, other):
        """Reflected subtraction: ``constant - die``."""
        if isinstance(other, int):
            return Die._from_expr(_BinaryExpr('-', Die._from_expr(_ScalarExpr(other)), self))
        return NotImplemented

    def __mul__(self, other):
        """Multiplication with AnyDice-friendly semantics.

        Behavior depends on the operands:

        - ``positive_int * die`` or ``die * positive_int``:
          roll the die that many times and sum — identical to NdM syntax,
          so ``2 * d(6)`` equals ``parse("2d6")``.
        - ``die * die`` (neither side constant): Cartesian product of
          faces, e.g. ``d(6) * d(6)`` yields products 1..36.
        - Anything else involving an int: element-wise scalar product.

        Returns:
            The resulting Die, or ``NotImplemented`` for unsupported types.
        """
        if isinstance(other, int) and other >= 1:
            return Die._from_expr(_RepeatExpr(other, self))
        if isinstance(other, Die):
            if isinstance(self._expr, _ScalarExpr) and self._expr.value >= 1:
                return Die._from_expr(_RepeatExpr(self._expr.value, other))
            if isinstance(other._expr, _ScalarExpr) and other._expr.value >= 1:
                return Die._from_expr(_RepeatExpr(other._expr.value, self))
            return Die._from_expr(_BinaryExpr('*', self, other))
        s = self._check_scalar(other)
        if s is not None:
            return Die._from_expr(_BinaryExpr('*', self, s))
        return NotImplemented

    def __rmul__(self, other):
        """Reflected multiplication: ``positive_int * die`` sums *other* rolls."""
        if isinstance(other, int) and other >= 1:
            return Die._from_expr(_RepeatExpr(other, self))
        return NotImplemented

    def __floordiv__(self, other):
        """Integer division applied to every outcome pair."""
        return self._make_binary('//', other)

    def __rfloordiv__(self, other):
        """Reflected integer division: ``constant // die``."""
        if isinstance(other, int):
            return Die._from_expr(_BinaryExpr('//', Die._from_expr(_ScalarExpr(other)), self))
        return NotImplemented

    def __pow__(self, other):
        """Exponentiation applied to every outcome pair."""
        return self._make_binary('^', other)

    def __rpow__(self, other):
        """Reflected exponentiation: ``constant ^ die``."""
        if isinstance(other, int):
            return Die._from_expr(_BinaryExpr('^', Die._from_expr(_ScalarExpr(other)), self))
        return NotImplemented

    def __neg__(self):
        """Negate every outcome: ``-d(6)`` ranges over -6..-1."""
        return self._make_unary('-')

    def __pos__(self):
        """Identity applied elementwise (returns an equivalent Die)."""
        return self._make_unary('+')

    def __eq__(self, other):
        """Elementwise equality test yielding a die over 0/1 outcomes.

        Note:
            Deliberately *not* Python object-equality — following AnyDice,
            comparisons produce new dice. As a consequence Die instances
            are unhashable.
        """
        return self._make_binary('=', other)

    def __ne__(self, other):
        """Elementwise inequality test yielding a die over 0/1 outcomes."""
        return self._make_binary('!=', other)

    def __lt__(self, other):
        """Elementwise less-than test yielding a die over 0/1 outcomes."""
        return self._make_binary('<', other)

    def __gt__(self, other):
        """Elementwise greater-than test yielding a die over 0/1 outcomes."""
        return self._make_binary('>', other)

    def __le__(self, other):
        """Elementwise at-most test yielding a die over 0/1 outcomes."""
        return self._make_binary('<=', other)

    def __ge__(self, other):
        """Elementwise at-least test yielding a die over 0/1 outcomes."""
        return self._make_binary('>=', other)

    def __and__(self, other):
        """Logical AND of two boolean-valued dice (1 only when both are 1)."""
        return self._make_binary('&', other)

    def __or__(self, other):
        """Logical OR of two boolean-valued dice (1 when either is nonzero)."""
        return self._make_binary('|', other)

    def __invert__(self):
        """Logical NOT: maps 0 to 1 and every non-zero outcome to 0."""
        return self._make_unary('!')

    def advantage(self):
        """Roll twice, keep the higher result (D&D advantage / PF2e fortune).

        Returns:
            A new Die distributed as the maximum of two independent rolls
            of this die.

        Example:
            >>> round(Die.uniform(20).advantage().mean(), 4)
            13.825
        """
        return Die._from_expr(_AdvantageExpr('highest', self))

    def disadvantage(self):
        """Roll twice, keep the lower result (D&D disadvantage / PF2e misfortune).

        Returns:
            A new Die distributed as the minimum of two independent rolls
            of this die.
        """
        return Die._from_expr(_AdvantageExpr('lowest', self))

    def fortune(self):
        """Alias for :meth:`advantage` using Pathfinder 2e terminology."""
        return self.advantage()

    def misfortune(self):
        """Alias for :meth:`disadvantage` using Pathfinder 2e terminology."""
        return self.disadvantage()

    def roll(self, rng=None):
        """Simulate rolling this die once, returning a single outcome.

        The outcome is sampled from the distribution using exact integer
        weights. Unlike the statistic methods — which return deterministic
        aggregates — this draws a random value each call.

        Args:
            rng: Optional :class:`random.Random` instance to control the
                sampling. Pass a seeded Random for reproducible rolls:
                ``rng = random.Random(42)``; otherwise the global random
                state is used.

        Returns:
            An integer outcome of the die, drawn according to its
            probability distribution.

        Raises:
            ValueError: On an empty (zero-weight) distribution.

        Example:
            >>> d6 = Die.uniform(6)
            >>> d6.roll() in range(1, 7)
            True
        """
        dist = self._eval()
        values = list(dist.keys())
        weights = list(dist.values())
        if rng is None:
            rng = random
        return rng.choices(values, weights=weights, k=1)[0]

    def mean(self):
        """Expected value of the distribution.

        Returns:
            The exact arithmetic mean of all outcomes weighted by
            probability. 0.0 for an empty distribution.
        """
        dist = self._eval()
        total = sum(dist.values())
        if total == 0:
            return 0.0
        return sum(v * w for v, w in dist.items()) / total

    def stddev(self):
        """Population standard deviation of the distribution.

        Computed around :meth:`mean` with denominator N (matching the
        figure AnyDice displays next to each output).

        Returns:
            Non-negative float. 0.0 for degenerate distributions.
        """
        dist = self._eval()
        total = sum(dist.values())
        if total == 0:
            return 0.0
        mean = sum(v * w for v, w in dist.items()) / total
        variance = sum(w * (v - mean) ** 2 for v, w in dist.items()) / total
        return math.sqrt(variance)

    def prob(self, value):
        """Probability of rolling exactly *value*.

        Args:
            value: The integer outcome to look up.

        Returns:
            Float in [0.0, 1.0]. 0.0 if the outcome cannot occur.
        """
        dist = self._eval()
        total = sum(dist.values())
        if total == 0:
            return 0.0
        return dist.get(value, 0) / total

    def probabilities(self):
        """Full outcome table normalized to probabilities.

        Returns:
            Dict mapping every reachable integer outcome to its
            probability (floats in [0.0, 1.0], summing to ~1.0).
        """
        dist = self._eval()
        total = sum(dist.values())
        if total == 0:
            return {}
        return {v: w / total for v, w in dist.items()}

    def min_val(self):
        """Smallest possible outcome.

        Raises:
            ValueError: On an empty (zero-weight) distribution.
        """
        return min(self._eval().keys())

    def max_val(self):
        """Largest possible outcome.

        Raises:
            ValueError: On an empty (zero-weight) distribution.
        """
        return max(self._eval().keys())

    def __repr__(self):
        """Human-readable expression, e.g. ``d12 + d20 + 4``."""
        return repr(self._expr)
