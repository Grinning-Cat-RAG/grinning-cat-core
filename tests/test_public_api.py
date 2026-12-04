import importlib

import pytest

import cat


@pytest.mark.parametrize("name", ["CatForm", "form"])
def test_conversational_forms_are_not_exported(name):
    assert name not in cat.__all__
    assert not hasattr(cat, name)


def test_conversational_forms_module_is_gone():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("cat.looking_glass.mad_hatter.decorators.experimental.form")


def test_form_is_not_a_procedure_type():
    assert "form" not in [t.value for t in cat.CatProcedureType]


def test_typed_tool_arguments_replace_forms():
    """The README example that replaces conversational forms: typed, described tool arguments become the input schema."""
    from typing import Annotated, Literal
    from pydantic import Field

    @cat.tool(examples=["order a pizza"])
    def pizza_order(
        pizza_type: Annotated[str, Field(description="The pizza to order")],
        pizza_border: Literal["high", "low"],
        phone: Annotated[str, Field(max_length=10)],
        cat,
    ):
        """Order a pizza."""
        return f"{pizza_type} {pizza_border} {phone}"

    schema = pizza_order.input_schema
    assert set(schema["properties"]) == {"pizza_type", "pizza_border", "phone"}  # `cat` is not for the LLM to fill
    assert set(schema["required"]) == {"pizza_type", "pizza_border", "phone"}
    assert schema["properties"]["pizza_type"]["description"] == "The pizza to order"
    assert schema["properties"]["pizza_border"]["enum"] == ["high", "low"]
    assert schema["properties"]["phone"]["maxLength"] == 10
