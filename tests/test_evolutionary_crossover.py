import random

import pytest

from core.algorithms.evolutionary.interfaces import (
    EvolutionConfig,
    Individual,
)
from core.algorithms.evolutionary.crossover import (
    single_point_crossover,
    uniform_crossover,
)


def make_config(**overrides):
    values = {
        "lower_bounds": [0, 0, 0, 0],
        "upper_bounds": [10, 10, 10, 10],
    }
    values.update(overrides)
    return EvolutionConfig(**values)


def make_parents():
    return (
        Individual([1, 2, 3, 4], fitness=10),
        Individual([5, 6, 7, 8], fitness=20),
    )


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_crossover_returns_two_children(crossover):
    parent_a, parent_b = make_parents()

    children = crossover(
        parent_a,
        parent_b,
        make_config(),
        random.Random(42),
    )

    assert len(children) == 2
    assert all(isinstance(child, Individual) for child in children)


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_children_have_no_fitness_before_evaluation(crossover):
    parent_a, parent_b = make_parents()

    children = crossover(
        parent_a,
        parent_b,
        make_config(),
        random.Random(42),
    )

    assert all(child.fitness is None for child in children)


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_children_preserve_genome_dimensions(crossover):
    parent_a, parent_b = make_parents()

    children = crossover(
        parent_a,
        parent_b,
        make_config(),
        random.Random(42),
    )

    assert all(len(child.genome) == 4 for child in children)


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_children_inherit_genes_from_parents(crossover):
    parent_a, parent_b = make_parents()
    allowed = set(parent_a.genome + parent_b.genome)

    children = crossover(
        parent_a,
        parent_b,
        make_config(),
        random.Random(42),
    )

    for child in children:
        assert all(gene in allowed for gene in child.genome)


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_crossover_preserves_gene_bounds(crossover):
    parent_a, parent_b = make_parents()
    config = make_config()

    children = crossover(
        parent_a,
        parent_b,
        config,
        random.Random(42),
    )

    for child in children:
        for gene, lower, upper in zip(
            child.genome,
            config.lower_bounds,
            config.upper_bounds,
        ):
            assert lower <= gene <= upper


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_crossover_does_not_modify_parents(crossover):
    parent_a, parent_b = make_parents()
    original_a = parent_a.genome
    original_b = parent_b.genome

    crossover(
        parent_a,
        parent_b,
        make_config(),
        random.Random(42),
    )

    assert parent_a.genome == original_a
    assert parent_b.genome == original_b


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_crossover_is_reproducible(crossover):
    parent_a, parent_b = make_parents()
    config = make_config()

    first = crossover(
        parent_a,
        parent_b,
        config,
        random.Random(123),
    )

    second = crossover(
        parent_a,
        parent_b,
        config,
        random.Random(123),
    )

    assert first == second


def test_single_point_crossover_uses_one_cut():
    parent_a, parent_b = make_parents()

    child_a, child_b = single_point_crossover(
        parent_a,
        parent_b,
        make_config(),
        random.Random(42),
    )

    cut = next(
        index
        for index, (a, b) in enumerate(
            zip(child_a.genome, parent_a.genome)
        )
        if a != b
    )

    assert child_a.genome[:cut] == parent_a.genome[:cut]
    assert child_a.genome[cut:] == parent_b.genome[cut:]

    assert child_b.genome[:cut] == parent_b.genome[:cut]
    assert child_b.genome[cut:] == parent_a.genome[cut:]


def test_uniform_crossover_preserves_gene_pairs():
    parent_a, parent_b = make_parents()

    child_a, child_b = uniform_crossover(
        parent_a,
        parent_b,
        make_config(),
        random.Random(42),
    )

    for index in range(4):
        assert {
            child_a.genome[index],
            child_b.genome[index],
        } == {
            parent_a.genome[index],
            parent_b.genome[index],
        }


def test_single_point_handles_one_dimensional_genomes():
    parent_a = Individual([2])
    parent_b = Individual([8])

    children = single_point_crossover(
        parent_a,
        parent_b,
        make_config(
            lower_bounds=[0],
            upper_bounds=[10],
        ),
        random.Random(42),
    )

    assert children[0].genome == (2.0,)
    assert children[1].genome == (8.0,)


def test_uniform_handles_one_dimensional_genomes():
    parent_a = Individual([2])
    parent_b = Individual([8])

    children = uniform_crossover(
        parent_a,
        parent_b,
        make_config(
            lower_bounds=[0],
            upper_bounds=[10],
        ),
        random.Random(42),
    )

    assert children[0].genome[0] in (2.0, 8.0)
    assert children[1].genome[0] in (2.0, 8.0)


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_crossover_rejects_wrong_parent_dimensions(crossover):
    with pytest.raises(ValueError, match="dimensions"):
        crossover(
            Individual([1, 2]),
            Individual([3, 4]),
            make_config(),
            random.Random(42),
        )


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_crossover_rejects_parent_outside_bounds(crossover):
    with pytest.raises(ValueError, match="outside"):
        crossover(
            Individual([1, 2, 3, 20]),
            Individual([5, 6, 7, 8]),
            make_config(),
            random.Random(42),
        )


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_crossover_rejects_invalid_parent(crossover):
    with pytest.raises(TypeError, match="parent_a"):
        crossover(
            "invalid",
            Individual([5, 6, 7, 8]),
            make_config(),
            random.Random(42),
        )


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_crossover_rejects_invalid_config(crossover):
    with pytest.raises(TypeError, match="config"):
        crossover(
            *make_parents(),
            None,
            random.Random(42),
        )


@pytest.mark.parametrize(
    "crossover",
    [single_point_crossover, uniform_crossover],
)
def test_crossover_rejects_invalid_random_generator(crossover):
    with pytest.raises(TypeError, match="random.Random"):
        crossover(
            *make_parents(),
            make_config(),
            None,
        )
