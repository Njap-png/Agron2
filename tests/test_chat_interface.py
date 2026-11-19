from types import SimpleNamespace

import pytest

from scripts.chat import AgronChatSession, main, run_chat


class FakeTokenizer:
    context_length = 20

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return text.split()

    def decode(self, token_ids, *, skip_special_tokens=True):
        return " ".join(token_ids)


class FakeGenerator:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.prompts = []
        self.responses = ["First response", "Second response"]

    def generate_text(self, prompt, config):
        self.prompts.append(prompt)
        return SimpleNamespace(text=self.responses.pop(0))


def test_send_message_generates_response_and_stores_history():
    generator = FakeGenerator()
    session = AgronChatSession(generator, max_new_tokens=2)

    response = session.send_message("Hello Agron")

    assert response == "First response"
    assert session.history == [
        ("User", "Hello Agron"),
        ("Assistant", "First response"),
    ]
    assert "User: Hello Agron" in generator.prompts[0]
    assert generator.prompts[0].endswith("Assistant:")


def test_conversation_history_is_included_in_next_prompt():
    generator = FakeGenerator()
    session = AgronChatSession(generator, max_new_tokens=2)

    session.send_message("First question")
    session.send_message("Second question")

    assert len(generator.prompts) == 2
    assert "First question" in generator.prompts[1]
    assert "First response" in generator.prompts[1]
    assert "Second question" in generator.prompts[1]


def test_clear_resets_conversation_history():
    generator = FakeGenerator()
    session = AgronChatSession(generator, max_new_tokens=2)

    session.send_message("Hello")
    session.clear()

    assert session.history == []


def test_old_history_is_removed_to_fit_context():
    generator = FakeGenerator()
    session = AgronChatSession(generator, max_new_tokens=2)

    session.history = [
        ("User", "old question with many old words"),
        ("Assistant", "old answer with many old words"),
        ("User", "new question"),
    ]

    prompt = session._build_prompt()

    assert "new question" in prompt
    assert "old question" not in prompt
    assert len(generator.tokenizer.encode(prompt)) <= 17


def test_long_latest_message_is_truncated_to_fit_context():
    generator = FakeGenerator()
    session = AgronChatSession(generator, max_new_tokens=2)

    session.history = [
        ("User", "one two three four five six seven eight nine ten eleven")
    ]

    prompt = session._build_prompt()

    assert "eleven" in prompt
    assert len(generator.tokenizer.encode(prompt)) <= 17


def test_empty_message_is_rejected():
    session = AgronChatSession(FakeGenerator(), max_new_tokens=2)

    with pytest.raises(ValueError, match="cannot be empty"):
        session.send_message("   ")


def test_invalid_generation_length_is_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        AgronChatSession(FakeGenerator(), max_new_tokens=0)


def test_help_and_clear_commands_work():
    generator = FakeGenerator()
    messages = iter(["/help", "Hello", "/clear", "/exit"])
    output = []

    run_chat(
        generator,
        input_fn=lambda prompt: next(messages),
        output_fn=output.append,
        max_new_tokens=2,
    )

    assert any("/help" in line for line in output)
    assert any("/clear" in line for line in output)
    assert any("history cleared" in line for line in output)
    assert len(generator.prompts) == 1


def test_exit_command_stops_chat():
    generator = FakeGenerator()
    messages = iter(["/exit"])
    output = []

    run_chat(
        generator,
        input_fn=lambda prompt: next(messages),
        output_fn=output.append,
        max_new_tokens=2,
    )

    assert any("Goodbye" in line for line in output)
    assert generator.prompts == []


def test_main_loads_generator_and_starts_chat():
    generator = FakeGenerator()
    captured = {}
    output = []

    def factory(device):
        captured["device"] = device
        return generator

    messages = iter(["/exit"])

    result = main(
        ["--max-new-tokens", "2"],
        generator_factory=factory,
        input_fn=lambda prompt: next(messages),
        output_fn=output.append,
    )

    assert result == 0
    assert captured["device"] == "cpu"
    assert any("loaded successfully" in line for line in output)


def test_main_reports_checkpoint_loading_error():
    output = []

    def failing_factory(device):
        raise RuntimeError("checkpoint unavailable")

    result = main(
        [],
        generator_factory=failing_factory,
        output_fn=output.append,
    )

    assert result == 1
    assert any("checkpoint unavailable" in line for line in output)
