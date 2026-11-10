import pytest

from core.algorithms.symbolic_reasoning import (
    And,
    Constant,
    Equivalent,
    FALSE,
    Implies,
    LogicExpression,
    LogicParseError,
    Not,
    Or,
    TRUE,
    Variable,
    apply_inference_rules,
    entails,
    is_contradiction,
    is_satisfiable,
    is_valid,
    parse_expression,
    truth_table,
)


# ============================================================
# Expression construction and validation
# ============================================================

def test_variable_evaluation():
    p = Variable("P")
    assert p.evaluate({"P": True}) is True
    assert p.evaluate({"P": False}) is False


@pytest.mark.parametrize("name", ["", " ", None, 123])
def test_variable_rejects_invalid_names(name):
    with pytest.raises(ValueError):
        Variable(name)


def test_constant_validation():
    assert Constant(True).evaluate({}) is True
    assert Constant(False).evaluate({}) is False

    with pytest.raises(TypeError):
        Constant(1)


def test_expression_rejects_non_expression_operands():
    p = Variable("P")

    with pytest.raises(TypeError):
        And(p, "Q")

    with pytest.raises(TypeError):
        Not("P")


def test_expression_operator_shortcuts():
    p = Variable("P")
    q = Variable("Q")

    assert (p & q).evaluate({"P": True, "Q": True})
    assert (p | q).evaluate({"P": False, "Q": True})
    assert (~p).evaluate({"P": False})
    assert p.implies(q).evaluate({"P": True, "Q": True})
    assert p.iff(q).evaluate({"P": True, "Q": True})


def test_missing_assignment_is_rejected():
    with pytest.raises(ValueError, match="Missing"):
        Variable("P").evaluate({})


def test_non_boolean_assignment_is_rejected():
    with pytest.raises(TypeError):
        Variable("P").evaluate({"P": 1})


def test_invalid_assignment_mapping_is_rejected():
    with pytest.raises(TypeError):
        Variable("P").evaluate(None)


def test_extra_assignment_values_are_validated():
    with pytest.raises(TypeError):
        Variable("P").evaluate({"P": True, "Q": 1})


def test_variables_are_collected_recursively():
    expression = (Variable("P") & Variable("Q")) | ~Variable("R")
    assert expression.variables() == frozenset({"P", "Q", "R"})


def test_expressions_are_immutable():
    p = Variable("P")

    with pytest.raises(AttributeError):
        p.name = "Q"


def test_expression_string_representations():
    p = Variable("P")
    q = Variable("Q")

    assert str(p) == "P"
    assert str(TRUE) == "True"
    assert str(FALSE) == "False"
    assert str(Not(p)) == "~(P)"
    assert str(And(p, q)) == "(P & Q)"
    assert str(Or(p, q)) == "(P | Q)"
    assert str(Implies(p, q)) == "(P -> Q)"
    assert str(Equivalent(p, q)) == "(P <-> Q)"


# ============================================================
# Expression evaluation
# ============================================================

@pytest.mark.parametrize(
    "expression, assignment, expected",
    [
        (And(Variable("P"), Variable("Q")), {"P": True, "Q": True}, True),
        (And(Variable("P"), Variable("Q")), {"P": True, "Q": False}, False),
        (Or(Variable("P"), Variable("Q")), {"P": False, "Q": True}, True),
        (Or(Variable("P"), Variable("Q")), {"P": False, "Q": False}, False),
        (Not(Variable("P")), {"P": True}, False),
        (Implies(Variable("P"), Variable("Q")), {"P": False, "Q": False}, True),
        (Implies(Variable("P"), Variable("Q")), {"P": True, "Q": False}, False),
        (Equivalent(Variable("P"), Variable("Q")), {"P": True, "Q": True}, True),
        (Equivalent(Variable("P"), Variable("Q")), {"P": True, "Q": False}, False),
    ],
)
def test_logical_operator_evaluation(expression, assignment, expected):
    assert expression.evaluate(assignment) is expected


# ============================================================
# Parser
# ============================================================

@pytest.mark.parametrize(
    "source, assignment, expected",
    [
        ("P AND Q", {"P": True, "Q": True}, True),
        ("NOT P", {"P": False}, True),
        ("P OR Q", {"P": False, "Q": True}, True),
        ("P -> Q", {"P": True, "Q": False}, False),
        ("P <-> Q", {"P": True, "Q": True}, True),
        ("(P OR Q) AND R", {"P": False, "Q": True, "R": True}, True),
        ("NOT P OR Q AND R", {"P": True, "Q": True, "R": True}, True),
        ("~P & Q | R", {"P": False, "Q": True, "R": False}, True),
        ("TRUE AND NOT FALSE", {}, True),
        ("p AND Q", {"p": True, "Q": True}, True),
    ],
)
def test_parser_valid_expressions(source, assignment, expected):
    assert parse_expression(source).evaluate(assignment) is expected


@pytest.mark.parametrize(
    "source",
    [
        "",
        "   ",
        "P AND",
        "AND P",
        "(P OR Q",
        "P Q",
        "P @ Q",
        "()",
        "P ->",
        "P <->",
        "P AND OR Q",
        "NOT",
        "(P))",
    ],
)
def test_parser_rejects_malformed_expressions(source):
    with pytest.raises(LogicParseError):
        parse_expression(source)


def test_parser_rejects_non_string_input():
    with pytest.raises(TypeError):
        parse_expression(None)


def test_parser_implication_is_right_associative():
    expression = parse_expression("P -> Q -> R")
    expected = Implies(
        Variable("P"),
        Implies(Variable("Q"), Variable("R")),
    )
    assert expression == expected


def test_parser_rejects_trailing_invalid_character():
    with pytest.raises(LogicParseError):
        parse_expression("P #")


# ============================================================
# Truth tables
# ============================================================

def test_truth_table_row_count():
    assert len(truth_table(Variable("P"))) == 2
    assert len(truth_table(Variable("P") & Variable("Q"))) == 4
    assert len(truth_table(TRUE)) == 1


def test_truth_table_has_deterministic_variable_order():
    rows = truth_table(Variable("Z") & Variable("A"))
    assert list(rows[0].assignment) == ["A", "Z"]


def test_truth_table_assignment_is_read_only():
    row = truth_table(Variable("P"))[0]

    with pytest.raises(TypeError):
        row.assignment["P"] = True


def test_and_truth_table():
    p, q = Variable("P"), Variable("Q")
    assert [row.result for row in truth_table(p & q)] == [
        False, False, False, True
    ]


def test_or_truth_table():
    p, q = Variable("P"), Variable("Q")
    assert [row.result for row in truth_table(p | q)] == [
        False, True, True, True
    ]


def test_implication_truth_table():
    p, q = Variable("P"), Variable("Q")
    assert [row.result for row in truth_table(Implies(p, q))] == [
        True, True, False, True
    ]


def test_tautology_detection():
    p = Variable("P")
    assert is_valid(Implies(p, p))


def test_contradiction_detection():
    p = Variable("P")
    assert is_contradiction(p & ~p)


def test_satisfiability_detection():
    p, q = Variable("P"), Variable("Q")
    assert is_satisfiable(p & q)
    assert not is_satisfiable(p & ~p)


def test_truth_table_rejects_non_expression():
    with pytest.raises(TypeError):
        truth_table("P")


@pytest.mark.parametrize("limit", [-1, 1.5, True])
def test_truth_table_rejects_invalid_variable_limit(limit):
    with pytest.raises(ValueError):
        truth_table(Variable("P"), max_variables=limit)


def test_truth_table_enforces_variable_limit():
    expression = Variable("P") & Variable("Q")

    with pytest.raises(ValueError, match="configured limit"):
        truth_table(expression, max_variables=1)


# ============================================================
# Inference rules
# ============================================================

def test_modus_ponens():
    p, q = Variable("P"), Variable("Q")
    steps = apply_inference_rules([Implies(p, q), p])

    assert any(
        step.rule == "modus_ponens" and step.conclusion == q
        for step in steps
    )


def test_modus_tollens():
    p, q = Variable("P"), Variable("Q")
    steps = apply_inference_rules([Implies(p, q), ~q])

    assert any(
        step.rule == "modus_tollens" and step.conclusion == ~p
        for step in steps
    )


def test_conjunction_introduction():
    p, q = Variable("P"), Variable("Q")
    steps = apply_inference_rules([p, q])

    assert any(
        step.rule == "conjunction_introduction"
        and step.conclusion == And(p, q)
        for step in steps
    )


def test_disjunctive_syllogism():
    p, q = Variable("P"), Variable("Q")
    steps = apply_inference_rules([Or(p, q), ~p])

    assert any(
        step.rule == "disjunctive_syllogism"
        and step.conclusion == q
        for step in steps
    )


def test_resolution():
    p, q, r = Variable("P"), Variable("Q"), Variable("R")
    steps = apply_inference_rules([Or(p, q), Or(~p, r)])

    assert any(
        step.rule == "resolution"
        and step.conclusion == Or(q, r)
        for step in steps
    )


def test_inference_rejects_invalid_premises():
    with pytest.raises(TypeError):
        apply_inference_rules([Variable("P"), "Q"])


def test_inference_rejects_non_iterable_premises():
    with pytest.raises(TypeError):
        apply_inference_rules(None)


def test_inference_does_not_duplicate_identical_rule_results():
    p, q = Variable("P"), Variable("Q")
    steps = apply_inference_rules([Implies(p, q), p])

    matching = [
        step for step in steps
        if step.rule == "modus_ponens" and step.conclusion == q
    ]
    assert len(matching) == 1


# ============================================================
# Logical entailment
# ============================================================

def test_entailment_modus_ponens():
    p, q = Variable("P"), Variable("Q")
    assert entails([Implies(p, q), p], q)


def test_entailment_modus_tollens():
    p, q = Variable("P"), Variable("Q")
    assert entails([Implies(p, q), ~q], ~p)


def test_entailment_conjunction_elimination():
    p, q = Variable("P"), Variable("Q")
    assert entails([And(p, q)], p)
    assert entails([And(p, q)], q)


def test_entailment_rejects_unsupported_conclusion():
    p, q = Variable("P"), Variable("Q")
    assert not entails([Or(p, q)], p)


def test_entailment_of_tautology_without_premises():
    p = Variable("P")
    assert entails([], Implies(p, p))


def test_inconsistent_premises_entail_any_conclusion():
    p, q = Variable("P"), Variable("Q")
    assert entails([p, ~p], q)


def test_entailment_rejects_invalid_inputs():
    p, q = Variable("P"), Variable("Q")

    with pytest.raises(TypeError):
        entails("P", q)

    with pytest.raises(TypeError):
        entails([p, "Q"], q)

    with pytest.raises(TypeError):
        entails([p], "Q")


def test_entailment_enforces_variable_limit():
    p, q = Variable("P"), Variable("Q")

    with pytest.raises(ValueError, match="configured limit"):
        entails([p], q, max_variables=1)


def test_entailment_rejects_invalid_variable_limit():
    p = Variable("P")

    with pytest.raises(ValueError):
        entails([], p, max_variables=-1)

    with pytest.raises(ValueError):
        entails([], p, max_variables=True)


# ============================================================
# Package integration
# ============================================================

def test_public_package_exports():
    import core.algorithms.symbolic_reasoning as symbolic

    expected = {
        "And",
        "Constant",
        "Equivalent",
        "FALSE",
        "Implies",
        "InferenceStep",
        "LogicExpression",
        "LogicParseError",
        "Not",
        "Or",
        "TRUE",
        "TruthTableRow",
        "Variable",
        "apply_inference_rules",
        "entails",
        "is_contradiction",
        "is_satisfiable",
        "is_valid",
        "parse_expression",
        "truth_table",
    }

    assert set(symbolic.__all__) == expected
    assert all(hasattr(symbolic, name) for name in expected)
