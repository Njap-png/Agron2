from pathlib import Path
import re

import torch
from torch.utils.data import Dataset

from data.validate_datasets import parse_records


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed_expanded"

DEFAULT_SUBJECTS = (
    "english",
    "mathematics",
    "python",
    "javascript",
    "cybersecurity",
    "science_physics",
)


class SFTDataset(Dataset):
    """Assistant-only supervised fine-tuning dataset."""

    def __init__(
        self,
        data_dir=DEFAULT_DATA_DIR,
        tokenizer=None,
        subjects=DEFAULT_SUBJECTS,
        max_length=512,
        overlap=128,
        example_ids_by_subject=None,
    ):
        if tokenizer is None:
            raise ValueError("A tokenizer must be provided.")

        if not isinstance(subjects, (list, tuple)) or not subjects:
            raise ValueError("subjects must be a non-empty list or tuple.")

        if (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or max_length < 2
        ):
            raise ValueError("max_length must be an integer of at least 2.")

        if (
            isinstance(overlap, bool)
            or not isinstance(overlap, int)
            or overlap < 0
        ):
            raise ValueError("overlap must be a non-negative integer.")

        for token_name in ("pad_token_id", "bos_token_id", "eos_token_id"):
            if not isinstance(getattr(tokenizer, token_name, None), int):
                raise ValueError(
                    f"Tokenizer must provide a valid {token_name}."
                )

        if not hasattr(tokenizer, "tokenizer"):
            raise TypeError(
                "Tokenizer must expose its low-level tokenizer as .tokenizer."
            )

        if not callable(getattr(tokenizer.tokenizer, "encode", None)):
            raise TypeError("Low-level tokenizer must provide encode().")

        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.subjects = tuple(subjects)
        self.max_length = max_length
        self.overlap = overlap
        self.examples = []
        self.skipped_examples = []
        self.source_example_count = 0
        self.selected_source_example_count = 0
        self.accepted_example_count = 0

        if len(set(self.subjects)) != len(self.subjects):
            raise ValueError("subjects must not contain duplicates.")

        for subject in self.subjects:
            if not isinstance(subject, str) or not subject:
                raise ValueError("Every subject must be a non-empty string.")

        if example_ids_by_subject is not None:
            if not isinstance(example_ids_by_subject, dict):
                raise TypeError("example_ids_by_subject must be a dictionary.")

            if set(example_ids_by_subject) != set(self.subjects):
                raise ValueError(
                    "example_ids_by_subject must contain exactly the selected subjects."
                )

            self.example_ids_by_subject = {}

            for subject in self.subjects:
                selected_ids = example_ids_by_subject[subject]

                if not isinstance(selected_ids, (list, tuple, set)):
                    raise TypeError(
                        f"Selected IDs for {subject!r} must be a list, tuple, or set."
                    )

                selected_ids = list(selected_ids)

                if any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 1
                    for value in selected_ids
                ):
                    raise ValueError(
                        f"Selected IDs for {subject!r} must be positive integers."
                    )

                if len(selected_ids) != len(set(selected_ids)):
                    raise ValueError(
                        f"Selected IDs for {subject!r} must not contain duplicates."
                    )

                self.example_ids_by_subject[subject] = set(selected_ids)
        else:
            self.example_ids_by_subject = None

        for subject in self.subjects:
            self._load_subject(subject)

    def _load_subject(self, subject):
        """Read a subject file and prepare its training windows."""
        path = self.data_dir / f"{subject}.txt"

        if not path.is_file():
            raise FileNotFoundError(
                f"Processed dataset file not found: {path}"
            )

        content = path.read_text(encoding="utf-8-sig")
        records = parse_records(content)

        if not records:
            raise ValueError(
                f"No User records were found in {path}."
            )

        first_user = re.search(r"(?m)^User:", content)

        global_system = ""

        if first_user:
            prefix = content[:first_user.start()].strip()

            if prefix.startswith("System:"):
                global_system = prefix

        system_text = (
            global_system + "\n"
            if global_system
            else ""
        )

        if self.example_ids_by_subject is not None:
            selected_ids = self.example_ids_by_subject[subject]
            invalid_ids = selected_ids - set(range(1, len(records) + 1))

            if invalid_ids:
                raise ValueError(
                    f"Selected IDs for {subject!r} do not exist: "
                    f"{sorted(invalid_ids)}"
                )
        else:
            selected_ids = None

        for example_id, original_record in enumerate(records, start=1):
            self.source_example_count += 1

            if selected_ids is not None and example_id not in selected_ids:
                continue

            self.selected_source_example_count += 1
            record = original_record

            # The parser attaches a leading system instruction to the
            # first record. Remove it before adding the instruction
            # consistently to every record.
            if global_system and record.startswith(global_system):
                record = record[len(global_system):].lstrip()

            prepared = self._prepare_record(
                subject=subject,
                example_id=example_id,
                record=record,
                system_text=system_text,
            )

            if prepared:
                self.accepted_example_count += 1

    def _prepare_record(
        self,
        subject,
        example_id,
        record,
        system_text,
    ):
        """Tokenize a conversation and create assistant-only windows."""
        assistant_match = re.search(
            r"(?m)^Assistant:",
            record,
        )

        if not assistant_match:
            raise ValueError(
                f"{subject} example {example_id} has no Assistant section."
            )

        answer = record[assistant_match.end():].strip()

        if not answer:
            raise ValueError(
                f"{subject} example {example_id} has an empty answer."
            )

        conversation = system_text + record
        answer_start = len(system_text) + assistant_match.end()

        encoded = self.tokenizer.tokenizer.encode(
            conversation,
            add_special_tokens=False,
        )

        token_ids = list(encoded.ids)
        offsets = list(encoded.offsets)

        if len(token_ids) != len(offsets):
            raise ValueError(
                "Tokenizer returned inconsistent token IDs and offsets."
            )

        prompt_ids = []
        answer_ids = []

        for token_id, offset in zip(token_ids, offsets):
            start, end = offset

            if start == end:
                raise ValueError(
                    f"{subject} example {example_id} contains a token "
                    "without a usable character offset."
                )

            if start < answer_start < end:
                raise ValueError(
                    f"{subject} example {example_id} has a token "
                    "crossing the prompt-answer boundary."
                )

            if start >= answer_start:
                answer_ids.append(token_id)
            else:
                prompt_ids.append(token_id)

        if not answer_ids:
            raise ValueError(
                f"{subject} example {example_id} has no answer tokens."
            )

        prefix_ids = [
            self.tokenizer.bos_token_id,
            *prompt_ids,
        ]

        available = self.max_length - len(prefix_ids) - 1

        if available < 1:
            self.skipped_examples.append({
                "subject": subject,
                "example_id": example_id,
                "reason": "prompt_exceeds_context",
                "prompt_token_count": len(prompt_ids),
                "required_minimum_tokens": len(prefix_ids) + 2,
                "max_length": self.max_length,
            })
            return False

        first_capacity = available

        # Preserve the complete prompt. Reduce overlap only when necessary
        # to guarantee room for at least one new answer token per window.
        effective_overlap = min(
            self.overlap,
            max(0, self.max_length - len(prefix_ids) - 2),
        )

        later_capacity = (
            self.max_length
            - len(prefix_ids)
            - effective_overlap
            - 1
        )

        if later_capacity < 1:
            raise ValueError(
                f"{subject} example {example_id} cannot fit a new "
                "answer token in a continuation window."
            )

        start = 0
        window_id = 0

        while start < len(answer_ids):
            if start == 0:
                context_ids = []
                capacity = first_capacity
            else:
                context_start = max(0, start - effective_overlap)
                context_ids = answer_ids[context_start:start]
                capacity = later_capacity

            end = min(start + capacity, len(answer_ids))
            new_answer_ids = answer_ids[start:end]
            is_final = end == len(answer_ids)

            input_ids = [
                *prefix_ids,
                *context_ids,
                *new_answer_ids,
            ]

            labels = (
                [-100] * (len(prefix_ids) + len(context_ids))
                + list(new_answer_ids)
            )

            if is_final:
                input_ids.append(self.tokenizer.eos_token_id)
                labels.append(self.tokenizer.eos_token_id)

            if len(input_ids) > self.max_length:
                raise RuntimeError(
                    "Internal error: an SFT window exceeds max_length."
                )

            self.examples.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": [1] * len(input_ids),
                "subject": subject,
                "example_id": example_id,
                "window_id": window_id,
            })

            start = end
            window_id += 1

        return True

    @property
    def skipped_counts(self):
        """Return the number of skipped source examples per subject."""
        counts = {}

        for item in self.skipped_examples:
            subject = item["subject"]
            counts[subject] = counts.get(subject, 0) + 1

        return counts

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate_sft_batch(batch, pad_token_id=0):
    """Pad SFT examples and mask padding positions in their labels."""
    if not isinstance(batch, (list, tuple)) or not batch:
        raise ValueError("Cannot collate an empty batch.")

    if (
        isinstance(pad_token_id, bool)
        or not isinstance(pad_token_id, int)
        or pad_token_id < 0
    ):
        raise ValueError("pad_token_id must be a non-negative integer.")

    required = {
        "input_ids",
        "labels",
        "attention_mask",
        "subject",
        "example_id",
        "window_id",
    }

    normalized = []
    maximum_length = 0

    for index, item in enumerate(batch):
        if not isinstance(item, dict):
            raise TypeError(f"Batch item {index} must be a dictionary.")

        missing = required - item.keys()

        if missing:
            raise ValueError(
                f"Batch item {index} is missing fields: {sorted(missing)}"
            )

        input_ids = list(item["input_ids"])
        labels = list(item["labels"])
        attention_mask = list(item["attention_mask"])

        if not input_ids:
            raise ValueError(f"Batch item {index} has empty input_ids.")

        if not (
            len(input_ids) == len(labels) == len(attention_mask)
        ):
            raise ValueError(
                f"Batch item {index} has inconsistent sequence lengths."
            )

        if any(mask not in (0, 1) for mask in attention_mask):
            raise ValueError(
                f"Batch item {index} has an invalid attention mask."
            )

        maximum_length = max(maximum_length, len(input_ids))

        normalized.append({
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "subject": item["subject"],
            "example_id": item["example_id"],
            "window_id": item["window_id"],
        })

    input_rows = []
    label_rows = []
    mask_rows = []

    for item in normalized:
        padding_length = maximum_length - len(item["input_ids"])

        input_rows.append(
            item["input_ids"] + [pad_token_id] * padding_length
        )
        label_rows.append(
            item["labels"] + [-100] * padding_length
        )
        mask_rows.append(
            item["attention_mask"] + [0] * padding_length
        )

    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
        "subjects": [item["subject"] for item in normalized],
        "example_ids": [item["example_id"] for item in normalized],
        "window_ids": [item["window_id"] for item in normalized],
    }
