from random import Random


def create_stratified_split(
    subject_example_counts,
    validation_fraction=0.05,
    seed=42,
):
    """Create a deterministic, subject-stratified source-example split."""

    if not isinstance(subject_example_counts, dict) or not subject_example_counts:
        raise ValueError("subject_example_counts must be a non-empty dictionary.")

    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not 0 < validation_fraction < 1
    ):
        raise ValueError("validation_fraction must be between 0 and 1.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    rng = Random(seed)
    train = {}
    validation = {}

    for subject, count in subject_example_counts.items():
        if not isinstance(subject, str) or not subject:
            raise ValueError("Every subject name must be a non-empty string.")

        if isinstance(count, bool) or not isinstance(count, int) or count < 2:
            raise ValueError(
                f"Subject {subject!r} must contain at least two examples."
            )

        example_ids = list(range(1, count + 1))
        validation_count = max(1, int(count * validation_fraction))

        if validation_count >= count:
            raise ValueError(
                f"Validation split would leave no training examples for {subject!r}."
            )

        validation_ids = sorted(
            rng.sample(example_ids, validation_count)
        )
        validation_set = set(validation_ids)

        train_ids = [
            example_id
            for example_id in example_ids
            if example_id not in validation_set
        ]

        train[subject] = train_ids
        validation[subject] = validation_ids

    return {
        "seed": seed,
        "validation_fraction": float(validation_fraction),
        "train": train,
        "validation": validation,
    }
