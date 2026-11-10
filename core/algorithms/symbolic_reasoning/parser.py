"""Parser for readable propositional logic expressions."""

from __future__ import annotations

import re

from core.algorithms.symbolic_reasoning.expressions import (
    And,
    Constant,
    Equivalent,
    Implies,
    LogicExpression,
    Not,
    Or,
    Variable,
)


_TOKEN_PATTERN = re.compile(
    r"\s*(<->|->|[()~!&|]|[A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)

_KEYWORDS = {
    "AND": "AND",
    "OR": "OR",
    "NOT": "NOT",
    "TRUE": "TRUE",
    "FALSE": "FALSE",
}


class LogicParseError(ValueError):
    """Raised when a propositional logic expression is malformed."""


def _tokenize(source: str) -> list[str]:
    if not isinstance(source, str):
        raise TypeError("Expression source must be a string.")

    if not source.strip():
        raise LogicParseError("Expression cannot be empty.")

    tokens = []
    position = 0

    while position < len(source):
        if source[position:].isspace():
            break

        match = _TOKEN_PATTERN.match(source, position)

        if match is None:
            raise LogicParseError(
                f"Invalid character at position {position}: "
                f"{source[position]!r}"
            )

        token = match.group(1)
        tokens.append(_KEYWORDS.get(token.upper(), token))
        position = match.end()

    return tokens


class _Parser:
    """Recursive-descent parser with explicit operator precedence."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.position = 0

    def _peek(self) -> str | None:
        if self.position >= len(self.tokens):
            return None
        return self.tokens[self.position]

    def _consume(self, expected: str | None = None) -> str:
        token = self._peek()

        if token is None:
            raise LogicParseError("Unexpected end of expression.")

        if expected is not None and token != expected:
            raise LogicParseError(
                f"Expected {expected!r}, but found {token!r}."
            )

        self.position += 1
        return token

    def parse(self) -> LogicExpression:
        expression = self._parse_equivalence()

        if self._peek() is not None:
            raise LogicParseError(
                f"Unexpected token: {self._peek()!r}."
            )

        return expression

    def _parse_equivalence(self) -> LogicExpression:
        expression = self._parse_implication()

        while self._peek() == "<->":
            self._consume("<->")
            right = self._parse_implication()
            expression = Equivalent(expression, right)

        return expression

    def _parse_implication(self) -> LogicExpression:
        expression = self._parse_or()

        if self._peek() == "->":
            self._consume("->")
            right = self._parse_implication()
            expression = Implies(expression, right)

        return expression

    def _parse_or(self) -> LogicExpression:
        expression = self._parse_and()

        while self._peek() == "OR" or self._peek() == "|":
            self._consume()
            expression = Or(expression, self._parse_and())

        return expression

    def _parse_and(self) -> LogicExpression:
        expression = self._parse_unary()

        while self._peek() == "AND" or self._peek() == "&":
            self._consume()
            expression = And(expression, self._parse_unary())

        return expression

    def _parse_unary(self) -> LogicExpression:
        if self._peek() in ("NOT", "~", "!"):
            self._consume()
            return Not(self._parse_unary())

        return self._parse_primary()

    def _parse_primary(self) -> LogicExpression:
        token = self._peek()

        if token is None:
            raise LogicParseError("Expected a variable or parenthesized expression.")

        if token == "(":
            self._consume("(")
            expression = self._parse_equivalence()
            self._consume(")")
            return expression

        if token == "TRUE":
            self._consume()
            return Constant(True)

        if token == "FALSE":
            self._consume()
            return Constant(False)

        if token in ("AND", "OR", "NOT", ")", "->", "<->", "&", "|"):
            raise LogicParseError(
                f"Unexpected operator or delimiter: {token!r}."
            )

        self._consume()
        return Variable(token)


def parse_expression(source: str) -> LogicExpression:
    """
    Parse a propositional logic formula into an expression tree.

    Supported operators:
        NOT: NOT, ~, !
        AND: AND, &
        OR: OR, |
        IMPLIES: ->
        EQUIVALENT: <->
    """
    return _Parser(_tokenize(source)).parse()
