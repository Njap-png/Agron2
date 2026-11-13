"""Autoregressive text generation engine for Agron."""

from __future__ import annotations

import torch

from core.interfaces import ModelOutput
from core.generation.config import GenerationConfig
from core.generation.interfaces import GenerationResult
from core.generation.logits_processors import (
    MinLengthProcessor,
    NoRepeatNGramProcessor,
    RepetitionPenaltyProcessor,
    SuppressTokensProcessor,
)
from core.generation.sampling import greedy_select, sample_next_token


class TextGenerator:
    """Generate token sequences from an autoregressive language model."""

    def __init__(self, model):
        if not callable(model):
            raise TypeError("model must be callable.")

        self.model = model

    def _get_model_device(self, fallback_device):
        if isinstance(self.model, torch.nn.Module):
            for tensor in list(self.model.parameters()) + list(
                self.model.buffers()
            ):
                return tensor.device

        return fallback_device

    def _get_context_length(self, config):
        if config.context_length is not None:
            return config.context_length

        value = getattr(self.model, "context_length", None)

        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
        ):
            return value

        return None

    def _validate_input(self, input_ids, config):
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a PyTorch tensor.")

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch_size, sequence_length]."
            )

        if input_ids.shape[0] == 0:
            raise ValueError("The input batch cannot be empty.")

        if input_ids.shape[1] == 0:
            raise ValueError("The input sequence cannot be empty.")

        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain integer token IDs.")

        vocab_size = getattr(self.model, "vocab_size", None)

        if vocab_size is not None:
            if (
                isinstance(vocab_size, bool)
                or not isinstance(vocab_size, int)
                or vocab_size <= 0
            ):
                raise ValueError("The model has an invalid vocab_size.")

            if torch.any(input_ids < 0) or torch.any(input_ids >= vocab_size):
                raise ValueError(
                    "input_ids contain token IDs outside the model vocabulary."
                )

            self._validate_token_configuration(config, vocab_size)

        return input_ids.to(dtype=torch.long)

    @staticmethod
    def _validate_token_configuration(config, vocab_size):
        token_ids = list(config.suppress_tokens)

        if config.eos_token_id is not None:
            token_ids.append(config.eos_token_id)

        if config.pad_token_id is not None:
            token_ids.append(config.pad_token_id)

        if any(token >= vocab_size for token in token_ids):
            raise ValueError("A configured token ID exceeds the vocabulary.")

    def _extract_logits(self, output, expected_batch, expected_sequence):
        if isinstance(output, ModelOutput):
            logits = output.logits
        elif isinstance(output, tuple):
            if not output:
                raise ValueError("The model returned an empty output tuple.")
            logits = output[0]
        else:
            logits = output

        if not isinstance(logits, torch.Tensor):
            raise TypeError(
                "The model must return vocabulary logits as a tensor."
            )

        if logits.ndim != 3:
            raise ValueError(
                "The model must return logits with shape "
                "[batch_size, sequence_length, vocabulary]. "
                "Hidden-state-only encoder outputs cannot be generated directly."
            )

        if logits.shape[0] != expected_batch:
            raise ValueError("Model logits have an unexpected batch size.")

        if logits.shape[1] != expected_sequence:
            raise ValueError("Model logits have an unexpected sequence length.")

        if logits.shape[-1] == 0:
            raise ValueError("Model logits have an empty vocabulary dimension.")

        expected_vocab_size = getattr(self.model, "vocab_size", None)
        if (
            expected_vocab_size is not None
            and logits.shape[-1] != expected_vocab_size
        ):
            raise ValueError(
                "Model output dimension does not match its declared vocabulary size; "
                "hidden-state-only outputs cannot be used for generation."
            )

        if not logits.is_floating_point():
            raise TypeError("Model logits must have a floating-point dtype.")

        if torch.isnan(logits).any() or torch.isposinf(logits).any():
            raise ValueError("Model logits contain invalid values.")

        if torch.isneginf(logits[:, -1, :]).all(dim=-1).any():
            raise ValueError(
                "At least one sequence has no valid next-token logits."
            )

        return logits

    def _forward(self, sequences, context_length):
        model_input = sequences

        if context_length is not None:
            model_input = model_input[:, -context_length:]

        output = self.model(model_input)

        logits = self._extract_logits(
            output,
            expected_batch=model_input.shape[0],
            expected_sequence=model_input.shape[1],
        )

        return logits[:, -1, :]

    @staticmethod
    def _build_processors(config):
        processors = []

        if config.repetition_penalty != 1.0:
            processors.append(
                RepetitionPenaltyProcessor(config.repetition_penalty)
            )

        if config.no_repeat_ngram_size > 0:
            processors.append(
                NoRepeatNGramProcessor(config.no_repeat_ngram_size)
            )

        if config.suppress_tokens:
            processors.append(
                SuppressTokensProcessor(config.suppress_tokens)
            )

        if config.min_new_tokens > 0:
            processors.append(
                MinLengthProcessor(
                    config.eos_token_id,
                    config.min_new_tokens,
                )
            )

        return processors

    @staticmethod
    def _process_logits(
        sequences,
        logits,
        generated_lengths,
        processors,
    ):
        for processor in processors:
            logits = processor(
                sequences,
                logits,
                generated_lengths,
            )

        return logits

    def _greedy_or_sample(
        self,
        input_ids,
        config,
        context_length,
        processors,
    ):
        sequences = input_ids.clone()
        batch_size = sequences.shape[0]
        device = sequences.device

        generated_lengths = torch.zeros(
            batch_size,
            dtype=torch.long,
            device=device,
        )

        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=device,
        )

        generator = None

        if config.do_sample and config.seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(config.seed)

        pad_token_id = (
            config.pad_token_id
            if config.pad_token_id is not None
            else 0
        )

        for _ in range(config.max_new_tokens):
            logits = self._forward(sequences, context_length)

            logits = self._process_logits(
                sequences,
                logits,
                generated_lengths,
                processors,
            )

            if config.do_sample:
                next_tokens = sample_next_token(
                    logits,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                    typical_p=config.typical_p,
                    min_p=config.min_p,
                    epsilon_cutoff=config.epsilon_cutoff,
                    eta_cutoff=config.eta_cutoff,
                    generator=generator,
                )
            else:
                next_tokens = greedy_select(logits)

            next_tokens = torch.where(
                finished,
                torch.full_like(next_tokens, pad_token_id),
                next_tokens,
            )

            active = ~finished
            generated_lengths += active.long()

            sequences = torch.cat(
                [sequences, next_tokens.unsqueeze(-1)],
                dim=-1,
            )

            if config.eos_token_id is not None:
                newly_finished = (
                    active
                    & (next_tokens == config.eos_token_id)
                    & (generated_lengths >= config.min_new_tokens)
                )

                finished |= newly_finished

                if finished.all():
                    break

        return GenerationResult(
            sequences=sequences,
            generated_lengths=generated_lengths,
            finished=finished,
        )

    def _beam_search(
        self,
        input_ids,
        config,
        context_length,
        processors,
    ):
        batch_size = input_ids.shape[0]
        num_beams = config.num_beams
        device = input_ids.device

        sequences = input_ids.repeat_interleave(num_beams, dim=0)

        beam_scores = torch.full(
            (batch_size, num_beams),
            float("-inf"),
            dtype=torch.float32,
            device=device,
        )
        beam_scores[:, 0] = 0.0

        generated_lengths = torch.zeros(
            (batch_size, num_beams),
            dtype=torch.long,
            device=device,
        )

        finished = torch.zeros(
            (batch_size, num_beams),
            dtype=torch.bool,
            device=device,
        )

        pad_token_id = (
            config.pad_token_id
            if config.pad_token_id is not None
            else (
                config.eos_token_id
                if config.eos_token_id is not None
                else 0
            )
        )

        for _ in range(config.max_new_tokens):
            logits = self._forward(sequences, context_length)

            logits = self._process_logits(
                sequences,
                logits,
                generated_lengths.reshape(-1),
                processors,
            )

            log_probabilities = torch.log_softmax(
                logits.float(),
                dim=-1,
            )

            if finished.any():
                flat_finished = finished.reshape(-1)
                log_probabilities[flat_finished] = float("-inf")
                log_probabilities[flat_finished, pad_token_id] = 0.0

            vocab_size = log_probabilities.shape[-1]

            candidate_scores = (
                log_probabilities.reshape(
                    batch_size,
                    num_beams,
                    vocab_size,
                )
                + beam_scores.unsqueeze(-1)
            )

            candidate_scores = candidate_scores.reshape(
                batch_size,
                num_beams * vocab_size,
            )

            next_scores, next_indices = torch.topk(
                candidate_scores,
                k=num_beams,
                dim=-1,
            )

            parent_beams = torch.div(
                next_indices,
                vocab_size,
                rounding_mode="floor",
            )
            next_tokens = next_indices.remainder(vocab_size)

            offsets = (
                torch.arange(batch_size, device=device).unsqueeze(1)
                * num_beams
            )
            parent_indices = (offsets + parent_beams).reshape(-1)

            parent_sequences = sequences.index_select(
                0,
                parent_indices,
            )

            parent_finished = finished.gather(1, parent_beams)
            parent_lengths = generated_lengths.gather(1, parent_beams)

            active = ~parent_finished
            parent_lengths = parent_lengths + active.long()

            sequences = torch.cat(
                [
                    parent_sequences,
                    next_tokens.reshape(-1, 1),
                ],
                dim=-1,
            )

            if config.eos_token_id is not None:
                newly_finished = (
                    active
                    & (next_tokens == config.eos_token_id)
                    & (parent_lengths >= config.min_new_tokens)
                )
                finished = parent_finished | newly_finished
            else:
                finished = parent_finished

            generated_lengths = parent_lengths
            beam_scores = next_scores

            if config.early_stopping and finished.all():
                break

        normalized_scores = beam_scores / (
            generated_lengths.clamp(min=1).float()
            ** config.length_penalty
        )

        best_indices = normalized_scores.argmax(dim=-1)
        offsets = torch.arange(batch_size, device=device) * num_beams
        best_flat_indices = offsets + best_indices

        best_sequences = sequences.index_select(0, best_flat_indices)

        best_lengths = generated_lengths[
            torch.arange(batch_size, device=device),
            best_indices,
        ]

        best_finished = finished[
            torch.arange(batch_size, device=device),
            best_indices,
        ]

        best_scores = normalized_scores[
            torch.arange(batch_size, device=device),
            best_indices,
        ]

        return GenerationResult(
            sequences=best_sequences,
            generated_lengths=best_lengths,
            finished=best_finished,
            sequence_scores=best_scores,
        )

    def generate(
        self,
        input_ids: torch.Tensor,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        """Generate sequences using greedy decoding, sampling, or beam search."""
        if config is None:
            config = GenerationConfig()

        if not isinstance(config, GenerationConfig):
            raise TypeError("config must be a GenerationConfig instance.")

        input_ids = self._validate_input(input_ids, config)

        device = self._get_model_device(input_ids.device)
        input_ids = input_ids.to(device=device)

        if config.max_new_tokens == 0:
            batch_size = input_ids.shape[0]

            return GenerationResult(
                sequences=input_ids.clone(),
                generated_lengths=torch.zeros(
                    batch_size,
                    dtype=torch.long,
                    device=device,
                ),
                finished=torch.zeros(
                    batch_size,
                    dtype=torch.bool,
                    device=device,
                ),
            )

        context_length = self._get_context_length(config)
        processors = self._build_processors(config)

        if isinstance(self.model, torch.nn.Module):
            module_states = [
                (module, module.training)
                for module in self.model.modules()
            ]
            self.model.eval()
        else:
            module_states = []

        try:
            with torch.inference_mode():
                if config.num_beams > 1:
                    return self._beam_search(
                        input_ids,
                        config,
                        context_length,
                        processors,
                    )

                return self._greedy_or_sample(
                    input_ids,
                    config,
                    context_length,
                    processors,
                )
        finally:
            for module, training_state in module_states:
                module.training = training_state
