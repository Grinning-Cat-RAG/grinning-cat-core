"""Unit tests for the shared StructuredLLM utility (native path + JSON-schema fallback)."""

import inspect

import pytest
from langchain_core.language_models import LLM
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from cat.services.structured_llm import (
    StructuredLLM,
    StructuredLLMError,
    StructuredLLMResult,
)


class Person(BaseModel):
    name: str
    age: int


PERSON_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
}


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeNativeLLM:
    """LLM exposing with_structured_output: the native branch must be used."""

    def __init__(self, result):
        self._result = result
        self.output_model = None
        self.inputs = []

    def with_structured_output(self, output_model):
        self.output_model = output_model
        return self

    async def ainvoke(self, prompt, config=None):
        self.inputs.append(prompt)
        return self._result


class _FakeFallbackLLM:
    """LLM without with_structured_output: the JSON-schema fallback must be used."""

    def __init__(self, content):
        self._content = content
        self.prompts = []

    async def ainvoke(self, prompt, config=None):
        self.prompts.append(prompt)
        return _FakeMessage(self._content)


class _BaseLanguageModelWithoutNative(LLM):
    """BaseLanguageModel subclass inheriting the no-op with_structured_output."""

    prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-base-llm"

    def _call(self, prompt, stop=None, run_manager=None, **kwargs):
        self.prompts.append(prompt)
        return '{"name": "Ada", "age": 36}'


async def test_run_native_path_returns_model_and_json_text():
    person = Person(name="Ada", age=36)
    llm = _FakeNativeLLM(person)

    result = await StructuredLLM().run("extract", llm, Person)

    assert isinstance(result, StructuredLLMResult)
    assert result.model is person
    assert result.text == person.model_dump_json()
    assert llm.output_model is Person


async def test_run_native_path_raises_without_falling_back():
    class _BrokenNativeLLM:
        def with_structured_output(self, output_model):
            raise RuntimeError("no native support")

    with pytest.raises(StructuredLLMError) as exc:
        await StructuredLLM().run("extract", _BrokenNativeLLM(), Person)

    assert "Native structured output failed" in str(exc.value)
    assert exc.value.raw_text == ""


def test_supports_native_detects_real_override():
    assert StructuredLLM._supports_native(_FakeNativeLLM(Person(name="Ada", age=36))) is True
    assert StructuredLLM._supports_native(_FakeFallbackLLM("{}")) is False
    assert StructuredLLM._supports_native(_BaseLanguageModelWithoutNative()) is False


async def test_run_base_language_model_without_override_uses_fallback():
    llm = _BaseLanguageModelWithoutNative()

    result = await StructuredLLM().run("extract", llm, Person)

    assert isinstance(result.model, Person)
    assert result.model.name == "Ada"
    assert result.model.age == 36
    assert len(llm.prompts) == 1
    assert "JSON schema" in llm.prompts[0]


async def test_run_fallback_with_pydantic_model():
    llm = _FakeFallbackLLM('{"name": "Ada", "age": 36}')

    result = await StructuredLLM().run("extract", llm, Person)

    assert isinstance(result.model, Person)
    assert result.model.name == "Ada"
    assert result.text == '{"name": "Ada", "age": 36}'
    assert "JSON schema" in llm.prompts[0]


async def test_run_fallback_with_dict_schema():
    llm = _FakeFallbackLLM('{"name": "Ada", "age": 36}')

    result = await StructuredLLM().run("extract", llm, PERSON_SCHEMA)

    assert result.model == {"name": "Ada", "age": 36}
    assert result.text == '{"name": "Ada", "age": 36}'


async def test_run_native_passes_system_prompt_as_system_message():
    person = Person(name="Ada", age=36)
    llm = _FakeNativeLLM(person)

    await StructuredLLM().run("extract", llm, Person, system_prompt="You are a helpful extractor.")

    assert len(llm.inputs) == 1
    messages = llm.inputs[0]
    assert isinstance(messages, list)
    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == "You are a helpful extractor."
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "extract"
    assert "You are a helpful extractor." not in messages[1].content


async def test_run_fallback_passes_system_prompt_as_system_message():
    llm = _FakeFallbackLLM('{"name": "Ada", "age": 36}')

    await StructuredLLM().run(
        "extract", llm, Person, system_prompt="You are a helpful extractor."
    )

    assert len(llm.prompts) == 1
    messages = llm.prompts[0]
    assert isinstance(messages, list)
    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == "You are a helpful extractor."
    assert isinstance(messages[1], HumanMessage)
    assert "JSON schema" in messages[1].content
    assert "extract" in messages[1].content
    assert "You are a helpful extractor." not in messages[1].content


async def test_run_without_system_prompt_keeps_string_prompt():
    person = Person(name="Ada", age=36)
    native_llm = _FakeNativeLLM(person)
    fallback_llm = _FakeFallbackLLM('{"name": "Ada", "age": 36}')

    await StructuredLLM().run("extract", native_llm, Person)
    await StructuredLLM().run("extract", fallback_llm, Person)

    assert native_llm.inputs == ["extract"]
    assert isinstance(fallback_llm.prompts[0], str)
    assert "JSON schema" in fallback_llm.prompts[0]
    assert "extract" in fallback_llm.prompts[0]


def test_run_signature_accepts_system_prompt():
    params = inspect.signature(StructuredLLM.run).parameters

    assert "system_prompt" in params
    assert params["system_prompt"].default is None


def test_parse_valid_text_with_pydantic_model():
    result = StructuredLLM.parse('{"name": "Ada", "age": 36}', Person)

    assert isinstance(result.model, Person)
    assert result.text == '{"name": "Ada", "age": 36}'


def test_parse_valid_text_with_dict_schema():
    result = StructuredLLM.parse('{"name": "Ada", "age": 36}', PERSON_SCHEMA)

    assert result.model == {"name": "Ada", "age": 36}


def test_parse_invalid_text_raises_with_raw_text():
    with pytest.raises(StructuredLLMError) as exc:
        StructuredLLM.parse("this is not json", Person)

    assert exc.value.raw_text == "this is not json"
    assert "Failed to parse LLM output as structured JSON" in str(exc.value)


def test_parse_schema_mismatch_raises_with_raw_text():
    with pytest.raises(StructuredLLMError) as exc:
        StructuredLLM.parse('{"name": "Ada"}', PERSON_SCHEMA)

    assert exc.value.raw_text == '{"name": "Ada"}'
    assert "Failed to validate LLM output against JSON schema" in str(exc.value)


def test_parse_dict_schema_mismatch_raises_with_raw_text():
    raw = '{"name": "Alice", "age": "thirty"}'
    with pytest.raises(StructuredLLMError) as exc:
        StructuredLLM.parse(raw, PERSON_SCHEMA)

    assert exc.value.raw_text == raw
    assert "validate" in str(exc.value)


async def test_run_fallback_dict_schema_mismatch_raises_with_raw_text():
    raw = '{"name": "Alice", "age": "thirty"}'
    llm = _FakeFallbackLLM(raw)

    with pytest.raises(StructuredLLMError) as exc:
        await StructuredLLM().run("extract", llm, PERSON_SCHEMA)

    assert exc.value.raw_text == raw


def test_build_json_prompt_has_no_system_prompt():
    prompt = StructuredLLM._build_json_prompt(PERSON_SCHEMA, "Extract the person")

    assert "Return ONLY a single valid JSON object" in prompt
    assert '{"type": "object"' in prompt
    assert "system prompt" not in prompt.lower()
