"""Tests for the deterministic runaway-repetition guard (final and streaming output)."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.outputs import LLMResult

from cat.looking_glass.callbacks import WebSocketCallbackManager
from cat.looking_glass.repetition import (
    collapse_runaway_repetition,
    is_runaway_tail,
)
from cat.looking_glass.stray_cat import StrayCat
from cat.services.factory.agentic_workflow import BaseAgenticWorkflowHandler
from cat.services.memory.messages import UserMessage


class _FakeNotifier:
    def __init__(self):
        self.chat_tokens = []
        self.thinking = []

    async def send_chat_token(self, token):
        self.chat_tokens.append(token)

    async def send_llm_thinking(self, payload):
        self.thinking.append(payload)


def test_underscore_pair_run_collapses_to_at_most_120_chars():
    text = "\\_" * 5000
    result = collapse_runaway_repetition(text)
    assert len(result) <= 120
    assert result == "\\_" * 60


def test_single_char_run_collapses_to_at_most_120_chars():
    result = collapse_runaway_repetition("a" * 5000)
    assert len(result) <= 120
    assert result == "a" * 120


@pytest.mark.parametrize(
    "unit",
    ["a", "ab", "abc", "abcd", "abcde", "abcdef", "abcdefg", "abcdefgh"],
)
def test_periodic_units_of_length_1_to_8_collapse(unit):
    text = unit * (3000 // len(unit) + 1)
    result = collapse_runaway_repetition(text)
    assert len(result) <= 120
    assert result == unit * (120 // len(unit))


def test_normal_prose_over_3000_chars_is_unchanged():
    prose = "Questa e una frase di prosa normale che non contiene ripetizioni patologiche. " * 50
    assert len(prose) > 3000
    assert collapse_runaway_repetition(prose) == prose


def test_markdown_and_latex_with_few_underscores_are_unchanged():
    text = "# Titolo\n\n" + "Testo con $x_i$ e **grassetto** e _corsivo_. " * 60
    assert text.count("_") <= 200
    assert collapse_runaway_repetition(text) == text


def test_run_below_threshold_is_unchanged():
    text = "a" * 1999
    assert collapse_runaway_repetition(text) == text


def test_run_at_threshold_is_collapsed():
    result = collapse_runaway_repetition("a" * 2000)
    assert len(result) <= 120


def test_multiple_runaway_runs_are_collapsed_independently():
    text = "a" * 3000 + "x" + "b" * 3000
    result = collapse_runaway_repetition(text)
    assert result == "a" * 120 + "x" + "b" * 120


def test_custom_threshold_and_keep_chars():
    result = collapse_runaway_repetition("\\_" * 100, max_run_chars=50, keep_chars=10)
    assert result == "\\_" * 5


def test_keep_chars_keeps_at_least_one_whole_unit():
    result = collapse_runaway_repetition("abcdefgh" * 300, keep_chars=3)
    assert result == "abcdefgh"


def test_is_runaway_tail_detects_periodic_suffix():
    assert is_runaway_tail("\\_" * 1000) is True
    assert is_runaway_tail("a" * 2000) is True
    assert is_runaway_tail("prefix" + "\\_" * 1000) is True
    assert is_runaway_tail("\\_" * 999) is False
    assert is_runaway_tail("a" * 1999) is False
    assert is_runaway_tail("normal text") is False
    assert is_runaway_tail("\\_" * 1000 + "normal") is False


def _stray_for_a_turn(monkeypatch, run_agent, fast_reply=None):
    stray = object.__new__(StrayCat)
    stray.shutdown = lambda: None
    stray._agent_id = "agent"

    async def execute_hook(name, *args, caller=None):
        if name == "fast_reply":
            return fast_reply
        if name == "agent_fast_reply":
            return None
        return args[0] if args else None

    stray._plugin_manager = SimpleNamespace(execute_hook=execute_hook)
    stray.working_memory = SimpleNamespace(
        model_interactions=set(), user_message=None, context_memories=[], history=[]
    )
    embedder = SimpleNamespace(embed_query=lambda text: [0.0, 1.0])
    monkeypatch.setattr(
        StrayCat,
        "lizard",
        property(lambda self: SimpleNamespace(embedder=AsyncMock(return_value=embedder))),
    )
    monkeypatch.setattr(StrayCat, "get_procedures", AsyncMock(return_value=[]))
    monkeypatch.setattr(StrayCat, "recall_context_to_working_memory", AsyncMock())
    monkeypatch.setattr(StrayCat, "_run_agent", run_agent)
    return stray


def test_stray_cat_collapses_final_output(monkeypatch):
    from cat.looking_glass.models import AgenticWorkflowOutput

    async def agent(self, system_prompt, config, procedures_task):
        await procedures_task
        return AgenticWorkflowOutput(output="\\_" * 5000)

    stray = _stray_for_a_turn(monkeypatch, agent)
    answer = asyncio.run(stray(UserMessage(text="hi")))
    assert len(answer.text) <= 120


def test_stray_cat_collapses_fast_reply(monkeypatch):
    async def agent(self, system_prompt, config, procedures_task):
        raise AssertionError("agent should not run for a fast reply")

    stray = _stray_for_a_turn(monkeypatch, agent, fast_reply="\\_" * 5000)
    answer = asyncio.run(stray(UserMessage(text="hi")))
    assert len(answer.text) <= 120


def test_clean_response_output_is_collapsed_by_stray_cat(monkeypatch):
    from cat.looking_glass.models import AgenticWorkflowOutput

    cleaned = BaseAgenticWorkflowHandler._clean_response("<answer>" + "\\_" * 5000 + "</answer>")
    assert cleaned == "\\_" * 5000

    async def agent(self, system_prompt, config, procedures_task):
        await procedures_task
        return AgenticWorkflowOutput(output=cleaned)

    stray = _stray_for_a_turn(monkeypatch, agent)
    answer = asyncio.run(stray(UserMessage(text="hi")))
    assert len(answer.text) <= 120


def test_callback_suppresses_runaway_token_flood(monkeypatch):
    monkeypatch.setattr("cat.looking_glass.callbacks.get_env_bool", lambda name: False)
    notifier = _FakeNotifier()
    cb = WebSocketCallbackManager(notifier)

    async def run():
        await cb.on_chat_model_start({}, [[]])
        for _ in range(5000):
            await cb.on_llm_new_token("\\_")

    asyncio.run(run())

    forwarded_chars = sum(len(t) for t in notifier.chat_tokens)
    assert forwarded_chars < 5000 * 2
    assert cb._chat_suppressed is True


def test_callback_forwards_short_normal_stream(monkeypatch):
    monkeypatch.setattr("cat.looking_glass.callbacks.get_env_bool", lambda name: False)
    notifier = _FakeNotifier()
    cb = WebSocketCallbackManager(notifier)
    tokens = ["Ciao", " ", "come", " ", "stai", "?"]

    async def run():
        await cb.on_chat_model_start({}, [[]])
        for token in tokens:
            await cb.on_llm_new_token(token)

    asyncio.run(run())

    assert notifier.chat_tokens == tokens
    assert cb._chat_suppressed is False


def test_callback_does_not_raise_on_empty_tokens(monkeypatch):
    monkeypatch.setattr("cat.looking_glass.callbacks.get_env_bool", lambda name: False)
    notifier = _FakeNotifier()
    cb = WebSocketCallbackManager(notifier)

    async def run():
        await cb.on_chat_model_start({}, [[]])
        await cb.on_llm_new_token("")
        await cb.on_llm_new_token("ok")

    asyncio.run(run())

    assert notifier.chat_tokens == ["", "ok"]
    assert cb._chat_suppressed is False


def test_callback_resets_state_on_new_chat_model_start(monkeypatch):
    monkeypatch.setattr("cat.looking_glass.callbacks.get_env_bool", lambda name: False)
    notifier = _FakeNotifier()
    cb = WebSocketCallbackManager(notifier)

    async def run():
        await cb.on_chat_model_start({}, [[]])
        for _ in range(5000):
            await cb.on_llm_new_token("\\_")
        assert cb._chat_suppressed is True
        await cb.on_chat_model_start({}, [[]])
        assert cb._chat_suppressed is False
        assert cb._chat_tail == ""
        await cb.on_llm_new_token("ok")

    asyncio.run(run())

    assert notifier.chat_tokens[-1] == "ok"


def test_callback_resets_state_on_llm_end(monkeypatch):
    monkeypatch.setattr("cat.looking_glass.callbacks.get_env_bool", lambda name: False)
    notifier = _FakeNotifier()
    cb = WebSocketCallbackManager(notifier)

    async def run():
        await cb.on_chat_model_start({}, [[]])
        for _ in range(5000):
            await cb.on_llm_new_token("\\_")
        assert cb._chat_suppressed is True
        await cb.on_llm_end(LLMResult(generations=[]))
        assert cb._chat_suppressed is False
        assert cb._chat_tail == ""

    asyncio.run(run())


def test_callback_suppresses_flood_after_think_close_tag(monkeypatch):
    monkeypatch.setattr("cat.looking_glass.callbacks.get_env_bool", lambda name: False)
    notifier = _FakeNotifier()
    cb = WebSocketCallbackManager(notifier)

    async def run():
        await cb.on_chat_model_start({}, [[]])
        await cb.on_llm_new_token("<think>reasoning")
        await cb.on_llm_new_token("</think>" + "\\_" * 1000)

    asyncio.run(run())

    assert notifier.chat_tokens == []
    assert cb._chat_suppressed is True
    assert any("reasoning" in payload for payload in notifier.thinking)


def test_callback_forwards_pre_think_content(monkeypatch):
    monkeypatch.setattr("cat.looking_glass.callbacks.get_env_bool", lambda name: False)
    notifier = _FakeNotifier()
    cb = WebSocketCallbackManager(notifier)

    async def run():
        await cb.on_chat_model_start({}, [[]])
        await cb.on_llm_new_token("hello<think>reasoning")

    asyncio.run(run())

    assert notifier.chat_tokens == ["hello"]
    assert cb._chat_suppressed is False
    assert any("reasoning" in payload for payload in notifier.thinking)
