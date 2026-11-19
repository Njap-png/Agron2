"""Interactive command-line chat interface for Agron2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from core.generation.config import GenerationConfig
from core.generation.text_generator import AgronTextGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAX_NEW_TOKENS = 64


class AgronChatSession:
    """Manage conversation history and generate assistant responses."""

    def __init__(self, generator, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS):
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise TypeError("max_new_tokens must be an integer")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")

        self.generator = generator
        self.max_new_tokens = max_new_tokens
        self.history: list[tuple[str, str]] = []

        context_length = generator.tokenizer.context_length
        if max_new_tokens >= context_length - 1:
            raise ValueError(
                "max_new_tokens must leave room for a prompt and BOS token"
            )

    def clear(self) -> None:
        """Remove all conversation history."""
        self.history.clear()

    def _format_history(self, history: list[tuple[str, str]]) -> str:
        lines = [f"{role}: {content}" for role, content in history]
        lines.append("Assistant:")
        return "\n".join(lines)

    def _token_count(self, text: str) -> int:
        return len(
            self.generator.tokenizer.encode(
                text,
                add_special_tokens=False,
            )
        )

    def _build_prompt(self) -> str:
        """Fit recent conversation history into the model context."""
        history = list(self.history)
        context_length = self.generator.tokenizer.context_length

        # Reserve one position for the BOS token and the requested output.
        prompt_budget = context_length - 1 - self.max_new_tokens

        if prompt_budget < 1:
            raise ValueError("Insufficient context space for generation")

        prompt = self._format_history(history)

        # Remove the oldest complete messages first.
        while len(history) > 1 and self._token_count(prompt) > prompt_budget:
            history.pop(0)
            prompt = self._format_history(history)

        # If the latest user message alone is too long, retain its newest
        # tokens rather than exceeding the model context limit.
        if self._token_count(prompt) > prompt_budget:
            role, content = history[-1]
            template = self._format_history([(role, "")])
            available = prompt_budget - self._token_count(template)

            if available < 1:
                raise ValueError(
                    "The context limit is too small for the chat prompt"
                )

            token_ids = self.generator.tokenizer.encode(
                content,
                add_special_tokens=False,
            )

            if hasattr(self.generator.tokenizer, "decode"):
                while available > 0:
                    shortened = self.generator.tokenizer.decode(
                        token_ids[-available:],
                        skip_special_tokens=True,
                    )
                    candidate = self._format_history([(role, shortened)])
                    if self._token_count(candidate) <= prompt_budget:
                        prompt = candidate
                        break
                    available -= 1
                else:
                    raise ValueError(
                        "Could not fit the latest message into the context"
                    )
            else:
                raise ValueError(
                    "Tokenizer must provide decode() to truncate long messages"
                )

        return prompt

    def send_message(self, message: str) -> str:
        """Generate a response to a user message."""
        if not isinstance(message, str):
            raise TypeError("message must be a string")

        message = message.strip()
        if not message:
            raise ValueError("message cannot be empty")

        self.history.append(("User", message))
        prompt = self._build_prompt()

        result = self.generator.generate_text(
            prompt,
            GenerationConfig(
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            ),
        )

        response = result.text.strip()
        self.history.append(("Assistant", response))
        return response


def _checkpoint_is_fresh() -> bool:
    """Check whether checkpoint metadata identifies fresh random weights."""
    metadata_path = (
        PROJECT_ROOT
        / "checkpoints"
        / "agron2"
        / "initialization"
        / "metadata.json"
    )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        initialization = metadata.get("initialization", {})
        return (
            initialization.get("method") == "fresh_random_initialization"
        )
    except (OSError, ValueError, AttributeError):
        return False


def run_chat(
    generator,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> None:
    """Run the interactive terminal chat."""
    session = AgronChatSession(generator, max_new_tokens=max_new_tokens)

    output_fn("\nAgron2 interactive chat")
    output_fn("Type /help to see available commands.")
    output_fn("Type /exit to leave the chat.")

    if _checkpoint_is_fresh():
        output_fn(
            "WARNING: This checkpoint contains freshly initialized random "
            "weights. Responses are for pipeline testing, not reliable "
            "conversation or factual answers."
        )

    while True:
        try:
            message = input_fn("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nGoodbye.")
            break

        if not isinstance(message, str):
            output_fn("Please enter a text message.")
            continue

        message = message.strip()

        if not message:
            continue

        command = message.lower()

        if command in {"/exit", "/quit"}:
            output_fn("Goodbye.")
            break

        if command == "/help":
            output_fn(
                "Commands:\n"
                "  /help  - Show this help\n"
                "  /clear - Clear conversation history\n"
                "  /exit  - Exit Agron2 chat"
            )
            continue

        if command == "/clear":
            session.clear()
            output_fn("Conversation history cleared.")
            continue

        try:
            response = session.send_message(message)
            output_fn(f"\nAgron: {response}")
        except Exception as exc:
            output_fn(
                f"Generation error: {type(exc).__name__}: {exc}"
            )


def main(
    argv: list[str] | None = None,
    *,
    generator_factory=None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Load Agron2 and start the chat interface."""
    parser = argparse.ArgumentParser(
        description="Start the Agron2 interactive chat."
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Maximum number of tokens generated per response (default: 64).",
    )
    args = parser.parse_args(argv)

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")

    if generator_factory is None:
        generator_factory = AgronTextGenerator.from_pretrained

    output_fn("Loading Agron2 checkpoint...")

    try:
        generator = generator_factory(device="cpu")
    except Exception as exc:
        output_fn(
            f"Could not load Agron2: {type(exc).__name__}: {exc}"
        )
        return 1

    output_fn("Agron2 loaded successfully.")

    try:
        run_chat(
            generator,
            input_fn=input_fn,
            output_fn=output_fn,
            max_new_tokens=args.max_new_tokens,
        )
    except Exception as exc:
        output_fn(
            f"Could not start chat: {type(exc).__name__}: {exc}"
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
