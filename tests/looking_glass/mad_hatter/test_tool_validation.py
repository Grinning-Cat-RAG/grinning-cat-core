"""The arguments the LLM passes to a ``@tool`` are validated against the tool's signature before the tool runs: an
invalid or missing argument goes back to the LLM as an error message (so it can ask the user again), never into the
tool, and never as an exception that drops the whole tool run."""
from typing import Annotated, Literal

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from pydantic import BaseModel, Field

from cat import tool
from cat.looking_glass.mad_hatter.decorators.tool import CatTool

STRAY = object()  # what the agent injects as `cat`: validation never looks at it
CALLS = []


@tool
def pizza_order(
    pizza_type: Annotated[str, Field(description="The pizza to order")],
    pizza_border: Literal["high", "low"],
    phone: Annotated[str, Field(max_length=10)],
    cat,
):
    """Order a pizza."""
    CALLS.append((pizza_type, pizza_border, phone, cat))
    return f"ordered {pizza_type}"


@tool
async def verify_step(step_number: int, student_value: str, cat):
    """Verify a step."""
    CALLS.append((step_number, student_value, cat))
    return f"step {step_number} type {type(step_number).__name__}"


@tool
def untyped(topic, cat):
    """A tool without annotations, as many plugins write them."""
    CALLS.append((topic, cat))
    return f"about {topic}"


@tool
def no_cat(count: int):
    """A tool that does not ask for the cat."""
    CALLS.append((count,))
    return f"count {count}"


@tool
def string_annotations(count: "int", cat):
    """Annotations as strings (``from __future__ import annotations``)."""
    CALLS.append((count, cat))
    return f"count {count} type {type(count).__name__}"


class Address(BaseModel):
    city: str


@tool
def with_defaults(city: str, days: int = 3, address: Address | None = None, cat=None, **kwargs):
    """A tool with defaults, a model argument and extra keyword arguments (never filled by the LLM)."""
    CALLS.append((city, days, address, kwargs, cat))
    return f"{city} {days} {type(address).__name__}"


@tool
def refusing(value: int, cat):
    """A tool that reports an error to the LLM itself."""
    raise ToolException("The value is not available: ask for another one.")


@tool
def failing(value: int, cat):
    """A tool whose body fails."""
    raise ValueError("boom")


@pytest.fixture(autouse=True)
def _reset_calls():
    CALLS.clear()
    yield
    CALLS.clear()


async def _call(cat_tool: CatTool, args: dict, stray=STRAY) -> ToolMessage:
    if stray is not None:
        cat_tool.inject_stray_cat(stray)
    lc = await cat_tool.langchainfy()
    return await lc.ainvoke({"name": lc.name, "args": args, "id": "call-1", "type": "tool_call"})


async def test_valid_arguments_reach_the_tool_with_the_cat():
    msg = await _call(pizza_order, {"pizza_type": "Margherita", "pizza_border": "high", "phone": "123"})

    assert msg.status == "success"
    assert msg.content == "ordered Margherita"
    assert CALLS == [("Margherita", "high", "123", STRAY)]


@pytest.mark.parametrize("args, fields", [
    ({"pizza_type": "Margherita", "pizza_border": "medium", "phone": "123"}, ["pizza_border"]),
    ({"pizza_type": "Margherita", "pizza_border": "high", "phone": "123456789012345"}, ["phone"]),
    ({"pizza_type": "Margherita", "pizza_border": "high", "phone": ["123"]}, ["phone"]),  # a list, not a string
    ({"pizza_type": "Margherita"}, ["pizza_border", "phone"]),  # missing
])
async def test_invalid_arguments_go_back_to_the_llm_and_the_tool_does_not_run(args, fields):
    msg = await _call(pizza_order, args)

    assert msg.status == "error"
    assert "pizza_order" in msg.content
    for field in fields:
        assert field in msg.content
    assert "ask the user" in msg.content.lower()
    assert CALLS == []


async def test_the_values_are_converted_to_the_declared_types():
    msg = await _call(verify_step, {"step_number": "2", "student_value": "5"})

    assert msg.status == "success"
    assert msg.content == "step 2 type int"
    assert CALLS == [(2, "5", STRAY)]


async def test_an_async_tool_is_validated_too():
    msg = await _call(verify_step, {"step_number": "two", "student_value": "5"})

    assert msg.status == "error"
    assert "step_number" in msg.content
    assert CALLS == []


async def test_arguments_without_annotations_accept_any_value():
    msg = await _call(untyped, {"topic": {"any": ["value"]}})

    assert msg.status == "success"
    assert CALLS == [({"any": ["value"]}, STRAY)]


@pytest.mark.parametrize("stray", [STRAY, None])
async def test_a_tool_without_the_cat_is_validated_too(stray):
    no_cat.stray = None  # the module-level tool is shared between the cases
    bad = await _call(no_cat, {"count": "many"}, stray=stray)
    good = await _call(no_cat, {"count": "3"}, stray=stray)

    assert bad.status == "error"
    assert good.content == "count 3"
    assert CALLS == [(3,)]


async def test_string_annotations_are_resolved():
    msg = await _call(string_annotations, {"count": "4"})

    assert msg.content == "count 4 type int"


async def test_arguments_the_tool_does_not_declare_are_ignored():
    msg = await _call(no_cat, {"count": 1, "unexpected": "x"}, stray=None)

    assert msg.content == "count 1"


async def test_a_failure_of_the_tool_body_is_not_turned_into_a_validation_message():
    with pytest.raises(ValueError, match="boom"):
        await _call(failing, {"value": 1})


async def test_a_tool_rebuilt_from_the_procedural_memory_is_validated_too():
    from cat.looking_glass.mad_hatter.procedures import CatProcedure

    recall = (await pizza_order.to_document_recall())[0]
    rebuilt = CatProcedure.from_document_recall(recall, STRAY)  # what each conversation turn does

    msg = await _call(rebuilt, {"pizza_type": "Margherita", "pizza_border": "medium", "phone": "123"})

    assert isinstance(rebuilt, CatTool)
    assert msg.status == "error"
    assert CALLS == []


async def test_numbers_are_accepted_as_strings():
    """LLMs often send an answer like 3.14 or 5 as a JSON number, for an argument declared as a string."""
    msg = await _call(verify_step, {"step_number": 1, "student_value": 5})
    solution = await _call(pizza_order, {"pizza_type": "Margherita", "pizza_border": "low", "phone": 3.14})

    assert msg.status == "success"
    assert solution.status == "success"
    assert CALLS == [(1, "5", STRAY), ("Margherita", "low", "3.14", STRAY)]


async def test_missing_optional_arguments_take_their_default_and_models_arrive_as_instances():
    default = await _call(with_defaults, {"city": "Rome"})
    model = await _call(with_defaults, {"city": "Rome", "days": "2", "address": {"city": "Rome"}})

    assert default.content == "Rome 3 NoneType"
    assert model.content == "Rome 2 Address"
    assert CALLS[0] == ("Rome", 3, None, {}, STRAY)
    assert CALLS[1][2] == Address(city="Rome")


async def test_a_tool_exception_of_the_tool_goes_back_to_the_llm():
    msg = await _call(refusing, {"value": 1})

    assert msg.status == "error"
    assert msg.content == "The value is not available: ask for another one."
