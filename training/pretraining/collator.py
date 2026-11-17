"""Batch collation for raw-text causal language-model pretraining."""

import torch


REQUIRED_FIELDS = {
    "input_ids",
    "labels",
    "document_id",
    "source_id",
    "split",
    "window_id",
    "token_start",
    "token_end",
}


def collate_pretraining_batch(batch, pad_token_id=0):
    """Right-pad variable-length examples and mask padded labels.

    The Agron decoder currently does not accept an attention_mask argument.
    Right-padding is therefore used, with padded label positions set to -100
    so that the causal language-model loss ignores them.
    """
    if not isinstance(batch, (list, tuple)) or not batch:
        raise ValueError("Cannot collate an empty batch.")

    if (
        isinstance(pad_token_id, bool)
        or not isinstance(pad_token_id, int)
        or pad_token_id < 0
    ):
        raise ValueError("pad_token_id must be a non-negative integer.")

    normalized = []
    maximum_length = 0
    batch_split = None

    for index, item in enumerate(batch):
        if not isinstance(item, dict):
            raise TypeError(f"Batch item {index} must be a dictionary.")

        missing = REQUIRED_FIELDS - item.keys()
        if missing:
            raise ValueError(
                f"Batch item {index} is missing fields: {sorted(missing)}"
            )

        input_ids = item["input_ids"]
        labels = item["labels"]

        if not isinstance(input_ids, torch.Tensor):
            raise TypeError(
                f"Batch item {index} input_ids must be a torch.Tensor."
            )
        if not isinstance(labels, torch.Tensor):
            raise TypeError(
                f"Batch item {index} labels must be a torch.Tensor."
            )

        if input_ids.dtype != torch.long or labels.dtype != torch.long:
            raise TypeError(
                f"Batch item {index} input_ids and labels must use "
                "torch.long dtype."
            )

        if input_ids.ndim != 1 or labels.ndim != 1:
            raise ValueError(
                f"Batch item {index} input_ids and labels must be 1D."
            )

        if input_ids.numel() < 2:
            raise ValueError(
                f"Batch item {index} must contain at least two input tokens."
            )

        if input_ids.numel() != labels.numel():
            raise ValueError(
                f"Batch item {index} has inconsistent input and label lengths."
            )

        if torch.any(input_ids < 0).item():
            raise ValueError(
                f"Batch item {index} contains a negative input token ID."
            )

        if torch.any(labels < 0).item():
            raise ValueError(
                f"Batch item {index} contains a negative label."
            )

        document_id = item["document_id"]
        source_id = item["source_id"]
        split = item["split"]
        window_id = item["window_id"]
        token_start = item["token_start"]
        token_end = item["token_end"]

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(
                f"Batch item {index} has an invalid document_id."
            )
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(
                f"Batch item {index} has an invalid source_id."
            )
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Batch item {index} has an invalid split.")

        for name, value in (
            ("window_id", window_id),
            ("token_start", token_start),
            ("token_end", token_end),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"Batch item {index} {name} must be an integer."
                )

        if window_id < 0 or token_start < 0 or token_end <= token_start:
            raise ValueError(
                f"Batch item {index} has invalid window/token offsets."
            )

        if token_end - token_start != input_ids.numel():
            raise ValueError(
                f"Batch item {index} token offsets do not match "
                "the input sequence length."
            )

        if batch_split is None:
            batch_split = split
        elif split != batch_split:
            raise ValueError("A batch cannot mix dataset splits.")

        length = input_ids.numel()
        maximum_length = max(maximum_length, length)

        normalized.append({
            "input_ids": input_ids,
            "labels": labels,
            "document_id": document_id,
            "source_id": source_id,
            "split": split,
            "window_id": window_id,
            "token_start": token_start,
            "token_end": token_end,
            "length": length,
        })

    input_rows = []
    label_rows = []

    for item in normalized:
        padding_length = maximum_length - item["length"]

        padded_inputs = torch.cat((
            item["input_ids"],
            torch.full(
                (padding_length,),
                pad_token_id,
                dtype=torch.long,
                device=item["input_ids"].device,
            ),
        ))

        padded_labels = torch.cat((
            item["labels"],
            torch.full(
                (padding_length,),
                -100,
                dtype=torch.long,
                device=item["labels"].device,
            ),
        ))

        input_rows.append(padded_inputs)
        label_rows.append(padded_labels)

    return {
        "input_ids": torch.stack(input_rows),
        "labels": torch.stack(label_rows),
        "sequence_lengths": torch.tensor(
            [item["length"] for item in normalized],
            dtype=torch.long,
        ),
        "document_ids": [item["document_id"] for item in normalized],
        "source_ids": [item["source_id"] for item in normalized],
        "splits": [item["split"] for item in normalized],
        "window_ids": [item["window_id"] for item in normalized],
        "token_starts": [item["token_start"] for item in normalized],
        "token_ends": [item["token_end"] for item in normalized],
    }
