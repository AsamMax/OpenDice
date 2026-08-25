import math
import operator


def _cartesian(op, dist_a, dist_b):
    result = {}
    for v1, w1 in dist_a.items():
        for v2, w2 in dist_b.items():
            v = op(v1, v2)
            result[v] = result.get(v, 0) + w1 * w2
    return result


def _convolve_sum(dist, n):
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
    def eval(self):
        raise NotImplementedError

    def __repr__(self):
        raise NotImplementedError


class _RollExpr(_Expr):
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
    def __init__(self, outcomes):
        self.outcomes = dict(outcomes)

    def eval(self):
        return dict(self.outcomes)

    def __repr__(self):
        keys = sorted(self.outcomes)
        return "d{" + ", ".join(str(k) for k in keys) + "}"


class _ScalarExpr(_Expr):
    def __init__(self, value):
        self.value = value

    def eval(self):
        return {self.value: 1}

    def __repr__(self):
        return str(self.value)


class _BinaryExpr(_Expr):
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
    def __init__(self, count, operand):
        self.count = count
        self.operand = operand

    def eval(self):
        dist = self.operand._eval()
        return _convolve_sum(dist, self.count)

    def __repr__(self):
        return f"{self.count} * {self.operand._expr}"


class _AdvantageExpr(_Expr):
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
    def __init__(self, outcomes=None):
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
        die = object.__new__(cls)
        die._expr = expr
        return die

    @staticmethod
    def uniform(sides):
        if sides < 1:
            raise ValueError("Die must have at least 1 side")
        return Die._from_expr(_RollExpr(1, sides))

    @staticmethod
    def sum_of(n, sides):
        if n < 1:
            raise ValueError("Number of dice must be at least 1")
        if sides < 1:
            raise ValueError("Die must have at least 1 side")
        return Die._from_expr(_RollExpr(n, sides))

    @classmethod
    def _scalar(cls, value):
        return cls._from_expr(_ScalarExpr(value))

    def _eval(self):
        try:
            return self._cache
        except AttributeError:
            self._cache = self._expr.eval()
            return self._cache

    def _check_scalar(self, other):
        if isinstance(other, int):
            return Die._from_expr(_ScalarExpr(other))
        return None

    def _make_binary(self, op, other):
        if isinstance(other, Die):
            return Die._from_expr(_BinaryExpr(op, self, other))
        s = self._check_scalar(other)
        if s is not None:
            return Die._from_expr(_BinaryExpr(op, self, s))
        return NotImplemented

    def _make_unary(self, op):
        return Die._from_expr(_UnaryExpr(op, self))

    def __add__(self, other):
        return self._make_binary('+', other)

    def __radd__(self, other):
        if isinstance(other, int):
            return Die._from_expr(_BinaryExpr('+', Die._from_expr(_ScalarExpr(other)), self))
        return NotImplemented

    def __sub__(self, other):
        return self._make_binary('-', other)

    def __rsub__(self, other):
        if isinstance(other, int):
            return Die._from_expr(_BinaryExpr('-', Die._from_expr(_ScalarExpr(other)), self))
        return NotImplemented

    def __mul__(self, other):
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
        if isinstance(other, int) and other >= 1:
            return Die._from_expr(_RepeatExpr(other, self))
        return NotImplemented

    def __floordiv__(self, other):
        return self._make_binary('//', other)

    def __rfloordiv__(self, other):
        if isinstance(other, int):
            return Die._from_expr(_BinaryExpr('//', Die._from_expr(_ScalarExpr(other)), self))
        return NotImplemented

    def __pow__(self, other):
        return self._make_binary('^', other)

    def __rpow__(self, other):
        if isinstance(other, int):
            return Die._from_expr(_BinaryExpr('^', Die._from_expr(_ScalarExpr(other)), self))
        return NotImplemented

    def __neg__(self):
        return self._make_unary('-')

    def __pos__(self):
        return self._make_unary('+')

    def __eq__(self, other):
        return self._make_binary('=', other)

    def __ne__(self, other):
        return self._make_binary('!=', other)

    def __lt__(self, other):
        return self._make_binary('<', other)

    def __gt__(self, other):
        return self._make_binary('>', other)

    def __le__(self, other):
        return self._make_binary('<=', other)

    def __ge__(self, other):
        return self._make_binary('>=', other)

    def __and__(self, other):
        return self._make_binary('&', other)

    def __or__(self, other):
        return self._make_binary('|', other)

    def __invert__(self):
        return self._make_unary('!')

    def advantage(self):
        return Die._from_expr(_AdvantageExpr('highest', self))

    def disadvantage(self):
        return Die._from_expr(_AdvantageExpr('lowest', self))

    def fortune(self):
        return self.advantage()

    def misfortune(self):
        return self.disadvantage()

    def mean(self):
        dist = self._eval()
        total = sum(dist.values())
        if total == 0:
            return 0.0
        return sum(v * w for v, w in dist.items()) / total

    def stddev(self):
        dist = self._eval()
        total = sum(dist.values())
        if total == 0:
            return 0.0
        mean = sum(v * w for v, w in dist.items()) / total
        variance = sum(w * (v - mean) ** 2 for v, w in dist.items()) / total
        return math.sqrt(variance)

    def prob(self, value):
        dist = self._eval()
        total = sum(dist.values())
        if total == 0:
            return 0.0
        return dist.get(value, 0) / total

    def probabilities(self):
        dist = self._eval()
        total = sum(dist.values())
        if total == 0:
            return {}
        return {v: w / total for v, w in dist.items()}

    def min_val(self):
        return min(self._eval().keys())

    def max_val(self):
        return max(self._eval().keys())

    def __repr__(self):
        return repr(self._expr)
