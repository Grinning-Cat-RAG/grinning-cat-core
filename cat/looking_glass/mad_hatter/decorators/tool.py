import importlib
import inspect
import weakref
from typing import Any, Callable, List, Dict
from langchain_core.documents import Document as LangChainDocument
from langchain_core.tools import StructuredTool, ToolException
from fastmcp.tools.function_tool import ParsedFunction
from pydantic import BaseModel, ConfigDict, ValidationError, create_model
from slugify import slugify

from cat.looking_glass.mad_hatter.procedures import CatProcedure, CatProcedureType
from cat.services.memory.models import DocumentRecall


# the model validating the arguments of each tool function, built once: the procedures are rebuilt at every turn
_ARGUMENTS_MODELS: "weakref.WeakKeyDictionary[Callable, type[BaseModel]]" = weakref.WeakKeyDictionary()


def _arguments_model(func: Callable) -> type[BaseModel]:
    """The arguments the LLM fills (all of them but ``cat``), as a pydantic model: the annotations of the function,
    resolved in its module (string annotations included), with their defaults. An argument without annotation accepts
    any value."""
    if (model := _ARGUMENTS_MODELS.get(func)) is None:
        fields: Dict[str, Any] = {
            name: (
                Any if param.annotation is inspect.Parameter.empty else param.annotation,
                ... if param.default is inspect.Parameter.empty else param.default,
            )
            for name, param in inspect.signature(func).parameters.items()
            if name != "cat" and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }
        model = create_model(  # type: ignore[call-overload]
            f"{func.__name__}_arguments",
            # LLMs often send a number (an answer like 3.14) for a string argument
            __config__=ConfigDict(arbitrary_types_allowed=True, extra="ignore", coerce_numbers_to_str=True),
            __module__=func.__module__,
            **fields,
        )
        _ARGUMENTS_MODELS[func] = model
    return model


def _validation_message(tool_name: str, error: ValidationError) -> str:
    details = "; ".join(f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in error.errors())
    return (
        f"Invalid arguments for tool `{tool_name}`: {details}. "
        f"Ask the user for the correct values, then call the tool again."
    )


class CatTool(CatProcedure):
    model_config = ConfigDict(extra="allow")

    def __init__(
        self,
        name: str,
        func: Callable,
        description: str | None = None,
        input_schema: Dict | None = None,
        output_schema: Dict | None = None,
        examples: List[str] | None = None,
    ):
        self.name = slugify(name.strip(), separator="_")
        self.func = func
        self.description = description if description else (func.__doc__.strip() if func.__doc__ else "")
        self.input_schema = input_schema  # type: ignore[assignment]
        self.output_schema = output_schema  # type: ignore[assignment]
        self.examples = examples or []
        self._arguments_model = _arguments_model(func)  # fails at plugin load, not in a conversation

    def __repr__(self) -> str:
        return f"CatTool(name={self.name}, description={self.description})"

    @classmethod
    def from_decorated_function(
        cls,
        func: Callable,
        examples: List[str] | None = None,
    ) -> "CatTool":
        examples = examples or []
        parsed_function = ParsedFunction.from_function(
            func,
            exclude_args=["cat"],  # awesome, will only be used at execution
            validate=False,
        )

        return cls(
            func=func,
            name=parsed_function.name,
            description=parsed_function.description,
            input_schema=parsed_function.input_schema,
            output_schema=parsed_function.output_schema,
            examples=examples,
        )

    async def to_document_recall(self) -> List[DocumentRecall]:
        triggers_map = {
            "description": [f"{self.name}: {self.description}"],
            "examples": self.examples,
        }

        return [
            DocumentRecall(
                document=LangChainDocument(
                    page_content=trigger_content,
                    metadata={
                        "obj_data": {
                            "__class__": self.__class__.__name__,
                            "__module__": self.__class__.__module__,
                            "input_params": {
                                "name": self.name,
                                "func": {
                                    "module": self.func.__module__,
                                    "name": self.func.__name__,  # type: ignore[union-attr]
                                },
                                "description": self.description,
                                "input_schema": self.input_schema,
                                "output_schema": self.output_schema,
                                "examples": self.examples,
                            },
                        },
                        "source": self.name,
                        "type": str(self.type),
                        "trigger_type": trigger_type,
                    },
                ),
            )
            for trigger_type, trigger_list in triggers_map.items()
            for trigger_content in trigger_list  # type: ignore[union-attr]
        ]

    @classmethod
    def reconstruct_from_params(cls, input_params: Dict) -> "CatTool":
        # Parse the function reference
        obj_module_path = input_params["func"]["module"]
        obj_name = input_params["func"]["name"]
        obj_module = importlib.import_module(obj_module_path)
        func = getattr(obj_module, obj_name, None)
        if isinstance(func, CatTool):
            func = func.func  # unwrap: @tool replaces the module-level name with a CatTool

        # if func is still None, raise an error
        if func is None:
            raise ValueError(f"Function {obj_name} not found in module {obj_module_path}")

        # Create an instance with parsed params
        return cls(
            name=input_params["name"],
            func=func,
            description=input_params["description"],
            input_schema=input_params["input_schema"],
            output_schema=input_params["output_schema"],
            examples=input_params["examples"],
        )

    def _get_function(self) -> Callable:
        """The function the agent calls: the arguments of the LLM are validated first (an invalid or missing one is
        a ``ToolException``, its message goes back to the LLM), the ones the function does not declare are dropped,
        and the cat is passed as ``cat`` when the function declares it."""
        original_func = self.func
        model = self._arguments_model
        stray = self.stray
        with_cat = "cat" in inspect.signature(original_func).parameters and stray is not None  # type: ignore[arg-type]
        tool_name = self.name

        def arguments(kwargs: Dict) -> Dict:
            try:
                validated = model.model_validate(kwargs)
            except ValidationError as e:
                raise ToolException(_validation_message(tool_name, e)) from e
            values = {name: getattr(validated, name) for name in type(validated).model_fields}
            if with_cat:
                values["cat"] = stray
            return values

        if inspect.iscoroutinefunction(original_func):
            async def validated_func(**kwargs):
                return await original_func(**arguments(kwargs))
        else:
            def validated_func(**kwargs):
                return original_func(**arguments(kwargs))  # type: ignore[misc]

        return validated_func

    async def langchainfy(self) -> StructuredTool:
        """
        Convert CatProcedure to a langchain compatible StructuredTool object.

        Returns:
            The langchain compatible StructuredTool objects.
        """
        description = self.description + ("\n\nE.g.:\n" if self.examples else "")  # type: ignore[operator]
        for example in self.examples:  # type: ignore[union-attr]
            description += f"- {example}\n"

        kwargs = {
            "name": self.name,
            "description": description,
            "args_schema": self.input_schema,
            "handle_tool_error": True,  # an invalid argument goes back to the LLM, which asks the user again
        }
        fnc = self._get_function()
        kwargs["coroutine" if inspect.iscoroutinefunction(fnc) else "func"] = fnc  # type: ignore[assignment]

        return StructuredTool.from_function(**kwargs)

    @property
    def type(self) -> CatProcedureType:
        return CatProcedureType.TOOL

    @property
    def triggers_map(self) -> Dict[str, List[str]]:
        return {"description": [f"{self.name}: {self.description}"], "examples": self.examples} # type: ignore[union-attr]

def tool(
    *args: str | Callable, examples: List[str] | None = None
) -> Callable:
    """
    Make tools out of functions, can be used with or without arguments.
    Requires:
        - Function must have a docstring
    The arguments the LLM passes are validated against the annotations of the function (all of them but ``cat``) before
    it runs: an invalid or missing one goes back to the LLM as an error message.
    Examples:
        .. code-block:: python
            @tool
            def search_api(query: str) -> str:
                # Searches the API for the query.
                return "https://api.com/search?q=" + query
            @tool("search")
            def search_api(query: str) -> str:
                # Searches the API for the query.
                return "https://api.com/search?q=" + query
    """
    examples = examples or []

    def decorator() -> Callable:
        def _make_tool(func: Callable[[str], str]) -> CatTool:
            assert func.__doc__, "Function must have a docstring"
            tool_ = CatTool.from_decorated_function(func, examples=examples)
            return tool_

        return _make_tool

    # example usages: @tool("search") or @tool with a function as argument (e.g. @tool(func))
    if len(args) == 1:
        return decorator()(args[0]) if callable(args[0]) else decorator()

    # if there are no arguments; example usage: @tool
    if len(args) == 0:
        def _partial(func: Callable[[str], str]) -> CatTool:
            return decorator()(func)

        return _partial

    raise ValueError("Too many arguments for tool decorator")
