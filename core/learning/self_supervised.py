from core.learning.supervised import SupervisedLearning


class SelfSupervisedLearning(SupervisedLearning):
    """
    Causal language modelling using input tokens as their own targets.

    The model learns to predict each next token without requiring
    separately supplied labels.
    """

    learning_algorithm_name = "self_supervised"

    def train_step(self, model, batch, optimizer):
        if not isinstance(batch, dict):
            raise TypeError("batch must be a dictionary.")

        if "input_ids" not in batch:
            raise ValueError("batch must contain 'input_ids'.")

        input_ids = batch["input_ids"]

        return super().train_step(
            model=model,
            batch={
                "input_ids": input_ids,
                "labels": input_ids.clone(),
            },
            optimizer=optimizer,
        )
