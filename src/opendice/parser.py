"""Parser for AnyDice-style dice expressions.

Translates a text expression such as ``"1d12+1d20+4"`` into a lazily
evaluated :class:`opendice.die.Die`. The public entry point is :func:`parse`.

Supported syntax (highest to lowest precedence):

====  =====================================================================
Rank  Operators
====  =====================================================================
1     ``NdM`` / ``dM`` — dice pools; ``d{1,2,4}`` and ``d{-1..1}`` custom dice
2     unary ``-`` and ``!``
3     ``^`` exponentiation
4     ``*``, ``/`` (rejected: use ``//``), ``//`` integer division
5     binary ``+``, ``-``
6     comparisons ``=``, ``!=``, ``<``, ``>``, ``<=``, ``>=`` (yield 0/1)
7     ``&`` logical and
8     ``|`` logical or
====  =====================================================================

Whitespace is ignored. Compound dice such as ``(expr)dN`` are not
supported in expression form; construct them with ``Die.sum_of(n, sides)``
or repeat-summation instead.
"""

import re
from opendice.die import Die


# Token kind constants.
NUMBER = 'NUMBER'
D = 'D'
PLUS = 'PLUS'
MINUS = 'MINUS'
STAR = 'STAR'
SLASH = 'SLASH'
FLOORDIV = 'FLOORDIV'
CARET = 'CARET'
LPAREN = 'LPAREN'
RPAREN = 'RPAREN'
EQUAL = 'EQUAL'
NE = 'NE'
LT = 'LT'
GT = 'GT'
LE = 'LE'
GE = 'GE'
AND = 'AND'
OR = 'OR'
BANG = 'BANG'
LBRACE = 'LBRACE'
RBRACE = 'RBRACE'
COMMA = 'COMMA'
DOTDOT = 'DOTDOT'
EOF = 'EOF'

# Ordered longest-first so that multi-char operators win over their prefixes.
_TOKEN_SPEC = [
    (r'//',      FLOORDIV),
    (r'!=',      NE),
    (r'<=',      LE),
    (r'>=',      GE),
    (r'[0-9]+',  NUMBER),
    (r'd',       D),
    (r'\+',      PLUS),
    (r'-',       MINUS),
    (r'\*',      STAR),
    (r'/',       SLASH),
    (r'\^',      CARET),
    (r'\(',      LPAREN),
    (r'\)',      RPAREN),
    (r'=',       EQUAL),
    (r'<',       LT),
    (r'>',       GT),
    (r'&',       AND),
    (r'\|',      OR),
    (r'!',       BANG),
    (r'\{',      LBRACE),
    (r'\}',      RBRACE),
    (r',',       COMMA),
    (r'\.\.',    DOTDOT),
]

_TOKEN_RE = re.compile('|'.join(f'(?P<{name}>{pattern})' for pattern, name in _TOKEN_SPEC))


class _Token:
    """A lexical token: a kind tag plus an optional payload."""

    __slots__ = ('kind', 'value')

    def __init__(self, kind, value=None):
        self.kind = kind
        self.value = value

    def __repr__(self):
        if self.value is not None:
            return f'{self.kind}({self.value})'
        return self.kind


def _tokenize(text):
    """Split *text* into tokens, skipping whitespace.

    Raises:
        SyntaxError: On any character outside the supported alphabet.
    """
    tokens = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            if text[pos] in ' \t\n\r':
                pos += 1
                continue
            raise SyntaxError(f"Unexpected character {text[pos]!r} at position {pos}")
        kind = m.lastgroup
        val = m.group()
        if kind == NUMBER:
            val = int(val)
        tokens.append(_Token(kind, val if kind == NUMBER else None))
        pos = m.end()
    tokens.append(_Token(EOF))
    return tokens


class _Parser:
    """Recursive-descent parser producing Die objects from tokens.

    One method per precedence level; each level loops left-associatively
    over its operator and delegates downward for tighter-binding operands.
    """

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        """Return the upcoming token without consuming it."""
        return self.tokens[self.pos]

    def advance(self):
        """Consume and return the current token."""
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, *kinds):
        """Consume the current token, requiring one of *kinds*."""
        tok = self.peek()
        if tok.kind not in kinds:
            expected = '/'.join(kinds)
            raise SyntaxError(f"Expected {expected}, got {tok.kind}")
        return self.advance()

    def parse(self):
        """Parse a complete expression; trailing garbage is an error."""
        result = self._expression()
        if self.peek().kind != EOF:
            raise SyntaxError(f"Unexpected token {self.peek().kind} after expression")
        return result

    def _expression(self):
        """Entry point: lowest-precedence level."""
        return self._bool_or()

    def _bool_or(self):
        """Handle ``|`` (lowest precedence)."""
        left = self._bool_and()
        while self.peek().kind == OR:
            self.advance()
            right = self._bool_and()
            left = left | right
        return left

    def _bool_and(self):
        """Handle ``&``."""
        left = self._comparison()
        while self.peek().kind == AND:
            self.advance()
            right = self._comparison()
            left = left & right
        return left

    def _comparison(self):
        """Handle chained ``=``/``!=``/``<``/``>``/``<=``/``>=``."""
        left = self._addition()
        while self.peek().kind in (EQUAL, NE, LT, GT, LE, GE):
            op = self.advance().kind
            right = self._addition()
            if op == EQUAL:
                left = left == right
            elif op == NE:
                left = left != right
            elif op == LT:
                left = left < right
            elif op == GT:
                left = left > right
            elif op == LE:
                left = left <= right
            elif op == GE:
                left = left >= right
        return left

    def _addition(self):
        """Handle binary ``+`` and ``-``."""
        left = self._multiplication()
        while self.peek().kind in (PLUS, MINUS):
            op = self.advance().kind
            right = self._multiplication()
            if op == PLUS:
                left = left + right
            else:
                left = left - right
        return left

    def _multiplication(self):
        """Handle ``*``, ``//``; plain ``/`` is rejected in favor of ``//``."""
        left = self._power()
        while self.peek().kind in (STAR, SLASH, FLOORDIV):
            op = self.advance().kind
            right = self._power()
            if op == STAR:
                left = left * right
            elif op == FLOORDIV:
                left = left // right
            else:
                raise SyntaxError("Float division not supported, use //")
        return left

    def _power(self):
        """Handle ``^`` exponentiation (left-associative)."""
        left = self._unary()
        while self.peek().kind == CARET:
            self.advance()
            right = self._unary()
            left = left ** right
        return left

    def _unary(self):
        """Handle prefix ``-`` and ``!`` (right-associative via recursion)."""
        if self.peek().kind == MINUS:
            self.advance()
            return -self._unary()
        if self.peek().kind == BANG:
            self.advance()
            return ~self._unary()
        return self._primary()

    def _primary(self):
        """Parse atoms: numbers, parenthesized groups, and dice."""
        tok = self.peek()

        if tok.kind == NUMBER:
            val = self.advance().value
            # NUMBER followed by 'd' binds as an NdM pool: "2d6".
            if self.peek().kind == D:
                self.advance()
                return self._dice_rhs(left_val=val)
            return Die._scalar(val)

        if tok.kind == LPAREN:
            self.advance()
            expr = self._expression()
            self.expect(RPAREN)
            # (expr) followed by 'd' → NdM with dynamic N
            if self.peek().kind == D:
                self.advance()
                raise SyntaxError(
                    "Compound dice (expr)dN not supported in parser; "
                    "use Die.sum_of(n, sides) programmatically"
                )
            return expr

        if tok.kind == D:
            self.advance()
            return self._dice_rhs(left_val=None)

        raise SyntaxError(f"Unexpected token {tok.kind}")

    def _dice_rhs(self, left_val):
        """Parse everything after ``d``: either ``N`` or ``{sequence}``."""
        tok = self.peek()
        if tok.kind == NUMBER:
            sides = self.advance().value
            if left_val is not None:
                return Die.sum_of(left_val, sides)
            return Die.uniform(sides)
        if tok.kind == LBRACE:
            self.advance()
            seq = self._parse_seq()
            self.expect(RBRACE)
            if left_val is not None:
                raise SyntaxError("N d {seq} not supported")
            return Die(seq)
        raise SyntaxError(f"Expected number or '{{' after 'd', got {tok.kind}")

    def _parse_seq(self):
        """Parse comma-separated items inside ``d{...}`` into a face list."""
        items = []
        while self.peek().kind != RBRACE and self.peek().kind != EOF:
            items.extend(self._parse_seq_item())
            if self.peek().kind == COMMA:
                self.advance()
            elif self.peek().kind == RBRACE:
                break
            else:
                raise SyntaxError("Expected ',' or '}' in sequence")
        return items

    def _parse_seq_item(self):
        """Parse one sequence item: ``n`` or a range ``a..b`` (negatives OK)."""
        neg = -1 if self.peek().kind == MINUS else 1
        if neg == -1:
            self.advance()
        first_tok = self.expect(NUMBER)
        first_val = neg * first_tok.value
        if self.peek().kind == DOTDOT:
            self.advance()
            neg2 = -1 if self.peek().kind == MINUS else 1
            if neg2 == -1:
                self.advance()
            second_tok = self.expect(NUMBER)
            second_val = neg2 * second_tok.value
            step = 1 if second_val >= first_val else -1
            return list(range(first_val, second_val + step, step))
        return [first_val]


def parse(text):
    """Parse an AnyDice-style dice expression into a lazy :class:`Die`.

    Args:
        text: The expression to parse, e.g. ``"1d12+1d20+4"``,
            ``"(2d6+3)*2"``, ``"d{-1..1}"``, or ``"d20>10"``. See module
            docstring for the full grammar and operator precedence.

    Returns:
        A Die whose expression tree mirrors *text*. Statistics are only
        computed when requested (e.g. ``mean()``, ``prob()``).

    Raises:
        SyntaxError: On malformed input, unknown characters, unsupported
            constructs (compound ``(expr)dN`` dice), or plain ``/``
            division.

    Example:
        >>> roll = parse("1d12+1d20+4")
        >>> repr(roll)
        'd12 + d20 + 4'
        >>> roll.mean(), roll.prob(21)
        (21.0, 0.05)
    """
    tokens = _tokenize(text)
    parser = _Parser(tokens)
    return parser.parse()
