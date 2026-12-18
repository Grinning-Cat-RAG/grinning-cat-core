"""Shared, stateless structured-output helper for LLM calls.

``StructuredLLM.run(prompt, llm, output_model, system_prompt=None)`` asks the supplied
LLM for structured JSON. When the LLM overrides ``with_structured_output`` the native
branch is used and any failure raises ``StructuredLLMError`` (no silent fallback);
otherwise a JSON-schema prompt is sent and the reply is parsed/validated by
``StructuredLLM.parse``. The optional ``system_prompt`` is passed as a system message in
both paths, consistent with CAT's normal LLM calls (``AgenticWorkflowTask.system_prompt``
/ ``ChatPromptTemplate``).

``StructuredLLM.parse(text, output_model)`` is the parsing half alone: pydantic models
go through ``cat.utils.parse_json``, plain dict schemas through ``json.loads`` plus
``jsonschema.validate``. Both return ``StructuredLLMResult`` (``.text`` raw JSON,
``.model`` the parsed object) and raise ``StructuredLLMError`` carrying ``.raw_text``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import jsonschema
from jsonschema import ValidationError
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from cat.log import log
from cat.utils import parse_json


class StructuredLLMError(Exception):
    """Raised when the LLM output cannot be parsed/validated into the output model."""

    def __init__(self, message: str, raw_text: str):
        super().__init__(message)
        self.raw_text = raw_text


@dataclass
class StructuredLLMResult:
    text: str
    model: Any | None


class StructuredLLM:
    async def run(
        self,
        prompt: str,
        llm: Any,
        output_model: dict[str, Any] | type[BaseModel],
        system_prompt: str | None = None,
    ) -> StructuredLLMResult:
        """Run ``llm`` on ``prompt`` and return the structured result for ``output_model``.

        Uses the LLM's native ``with_structured_output`` when the concrete class
        overrides it; otherwise falls back to a JSON-schema prompt and parses the reply
        with ``parse``. When provided, ``system_prompt`` is passed as a system message in
        both paths, consistent with CAT's normal LLM calls
        (``AgenticWorkflowTask.system_prompt`` / ``ChatPromptTemplate``).
        """
        if self._supports_native(llm):
            return await self._run_native(prompt, llm, output_model, system_prompt)
        return await self._run_fallback(prompt, llm, output_model, system_prompt)

    @staticmethod
    def _supports_native(llm: Any) -> bool:
        # langchain-core defines ``with_structured_output`` on ``BaseLanguageModel`` as a
        # no-op that raises ``NotImplementedError``. Only treat it as a native path when
        # the concrete class (or instance) actually overrides it, otherwise fall back to
        # the prompt + jsonschema strategy.
        if getattr(llm, "with_structured_output", None) is None:
            return False
        return (
            getattr(type(llm), "with_structured_output", None)
            is not BaseLanguageModel.with_structured_output
        )

    @staticmethod
    def _is_pydantic(obj: Any) -> bool:
        return hasattr(obj, "model_json_schema")

    @staticmethod
    def _with_system_prompt(prompt: str, system_prompt: str | None) -> str | list[BaseMessage]:
        if system_prompt:
            return [SystemMessage(content=system_prompt), HumanMessage(content=prompt)]
        return prompt

    async def _run_native(
        self,
        prompt: str,
        llm: Any,
        output_model: Any,
        system_prompt: str | None = None,
    ) -> StructuredLLMResult:
        try:
            bounded = llm.with_structured_output(output_model)
            res = await bounded.ainvoke(
                self._with_system_prompt(prompt, system_prompt), config=RunnableConfig()
            )

            if hasattr(res, "model_dump_json"):
                text = res.model_dump_json()
                model = res
            elif isinstance(res, dict):
                text = json.dumps(res)
                if self._is_pydantic(output_model):
                    model = output_model(**res)
                else:
                    model = res
            else:
                text = str(res)
                model = None
                log.warning(
                    f"[StructuredLLM] Structured LLM returned non-structured result: {str(res)[:200]}"
                )
        except Exception as e:
            raw = getattr(e, "raw_text", "")
            raise StructuredLLMError(f"Native structured output failed: {e}", raw)

        return StructuredLLMResult(text=text, model=model)

    async def _run_fallback(
        self,
        prompt: str,
        llm: Any,
        output_model: Any,
        system_prompt: str | None = None,
    ) -> StructuredLLMResult:
        if self._is_pydantic(output_model):
            schema = output_model.model_json_schema()
        else:
            schema = output_model
        full_prompt = self._build_json_prompt(schema, prompt)

        raw = await llm.ainvoke(
            self._with_system_prompt(full_prompt, system_prompt), config=RunnableConfig()
        )
        text = getattr(raw, "content", str(raw))

        return self.parse(text, output_model)

    @classmethod
    def parse(cls, text: str, output_model: Any) -> StructuredLLMResult:
        """Parse/validate ``text`` into ``output_model`` (pydantic model or dict schema)."""
        try:
            if cls._is_pydantic(output_model):
                model = parse_json(text, output_model)
            else:
                model = json.loads(text)
                jsonschema.validate(model, output_model)
        except ValidationError as e:
            raise StructuredLLMError(
                f"Failed to validate LLM output against JSON schema: {e}", text
            )
        except Exception as e:
            raise StructuredLLMError(f"Failed to parse LLM output as structured JSON: {e}", text)

        return StructuredLLMResult(text=text, model=model)

    @staticmethod
    def _build_json_prompt(schema: dict[str, Any], prompt: str) -> str:
        schema_json = json.dumps(schema)
        return (
            "Return ONLY a single valid JSON object conforming to this JSON schema:\n"
            f"```json\n{schema_json}\n```\n\n"
            f"Input:\n{prompt}"
        )
