import re
from opendice.die import Die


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
    __slots__ = ('kind', 'value')
    def __init__(self, kind, value=None):
        self.kind = kind
        self.value = value

    def __repr__(self):
        if self.value is not None:
            return f'{self.kind}({self.value})'
        return self.kind


def _tokenize(text):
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
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos]

    def advance(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, *kinds):
        tok = self.peek()
        if tok.kind not in kinds:
            expected = '/'.join(kinds)
            raise SyntaxError(f"Expected {expected}, got {tok.kind}")
        return self.advance()

    def parse(self):
        result = self._expression()
        if self.peek().kind != EOF:
            raise SyntaxError(f"Unexpected token {self.peek().kind} after expression")
        return result

    def _expression(self):
        return self._bool_or()

    def _bool_or(self):
        left = self._bool_and()
        while self.peek().kind == OR:
            self.advance()
            right = self._bool_and()
            left = left | right
        return left

    def _bool_and(self):
        left = self._comparison()
        while self.peek().kind == AND:
            self.advance()
            right = self._comparison()
            left = left & right
        return left

    def _comparison(self):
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
        left = self._unary()
        while self.peek().kind == CARET:
            self.advance()
            right = self._unary()
            left = left ** right
        return left

    def _unary(self):
        if self.peek().kind == MINUS:
            self.advance()
            return -self._unary()
        if self.peek().kind == BANG:
            self.advance()
            return ~self._unary()
        return self._primary()

    def _primary(self):
        tok = self.peek()

        if tok.kind == NUMBER:
            val = self.advance().value
            # NUMBER followed by 'd' → dice roll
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
    tokens = _tokenize(text)
    parser = _Parser(tokens)
    return parser.parse()
