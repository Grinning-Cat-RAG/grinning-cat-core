"""Shared, stateless structured-output helper for LLM calls.

``StructuredLLM.run(prompt, llm, output_model, system_prompt=None)`` asks the supplied
LLM for structured JSON. When the LLM exposes ``with_structured_output`` the native
branch is used and any failure raises ``StructuredLLMError`` (no silent fallback);
otherwise a JSON-schema prompt is sent and the reply is parsed/validated by
``StructuredLLM.parse``.

``StructuredLLM.parse(text, output_model)`` is the parsing half alone: pydantic models
go through ``cat.utils.parse_json``, plain dict schemas through ``json.loads`` plus an
optional ``jsonschema.validate`` (``jsonschema`` is a gated optional import, never a
hard dependency). Both return ``StructuredLLMResult`` (``.text`` raw JSON, ``.model``
the parsed object) and raise ``StructuredLLMError`` carrying ``.raw_text``.

The module is import-safe: top-level imports are standard library only, every
third-party import (``langchain_core``, ``jsonschema``, pydantic, ``cat.utils``) is
lazy inside the function that needs it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # type hint only: nothing third-party is imported at module level
    from pydantic import BaseModel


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
        output_model: dict[str, Any] | type[BaseModel],  # lazy annotation (future import)
        system_prompt: str | None = None,
    ) -> StructuredLLMResult:
        if hasattr(llm, "with_structured_output"):
            return await self._run_native(prompt, llm, output_model)
        return await self._run_fallback(prompt, llm, output_model, system_prompt)

    @staticmethod
    def _is_pydantic(obj) -> bool:
        return hasattr(obj, "model_json_schema")

    async def _run_native(self, prompt: str, llm: Any, output_model: Any) -> StructuredLLMResult:
        # lazy import (import-safe rule)
        from langchain_core.runnables import RunnableConfig

        try:
            bounded = llm.with_structured_output(output_model)
            res = await bounded.ainvoke(prompt, config=RunnableConfig())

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
                # lazy import (import-safe rule): top level stays stdlib-only
                from cat.log import log

                log.warning(
                    f"[StructuredLLM] Structured LLM returned non-structured result: {str(res)[:200]}"
                )
        except Exception as e:
            raw = getattr(e, "raw_text", "")
            raise StructuredLLMError(f"Native structured output failed: {e}", raw)

        return StructuredLLMResult(text=text, model=model)

    async def _run_fallback(
        self, prompt: str, llm: Any, output_model: Any, system_prompt: str | None
    ) -> StructuredLLMResult:
        # lazy import (import-safe rule)
        from langchain_core.runnables import RunnableConfig

        if self._is_pydantic(output_model):
            schema = output_model.model_json_schema()
        else:
            schema = output_model
        full_prompt = self._build_json_prompt(schema, prompt, system_prompt)

        raw = await llm.ainvoke(full_prompt, config=RunnableConfig())
        text = getattr(raw, "content", str(raw))

        return self.parse(text, output_model)

    @classmethod
    def parse(cls, text: str, output_model: Any) -> StructuredLLMResult:
        """Parse/validate ``text`` into ``output_model`` (pydantic model or dict schema)."""
        try:
            import jsonschema  # gated: skip schema validation where unavailable
            from jsonschema import exceptions as jsonschema_exceptions
        except ImportError:
            jsonschema = None
            jsonschema_exceptions = None
        try:
            from cat.utils import parse_json
        except ImportError:
            # cat.utils not importable (e.g. standalone QA harness): fall back to plain json.
            parse_json = None

        try:
            if cls._is_pydantic(output_model):
                if parse_json is not None:
                    model = parse_json(text, output_model)
                else:
                    model = output_model(**json.loads(text))
            else:
                model = json.loads(text)
                if jsonschema is not None:
                    jsonschema.validate(model, output_model)
        except Exception as e:
            if jsonschema_exceptions is not None and isinstance(
                e, jsonschema_exceptions.ValidationError
            ):
                raise StructuredLLMError(
                    f"Failed to validate LLM output against JSON schema: {e}", text
                )
            raise StructuredLLMError(f"Failed to parse LLM output as structured JSON: {e}", text)

        return StructuredLLMResult(text=text, model=model)

    @staticmethod
    def _build_json_prompt(schema: dict[str, Any], prompt: str, system_prompt: str | None) -> str:
        schema_json = json.dumps(schema)
        if system_prompt:
            return (
                f"{system_prompt}\n\n"
                f"Return ONLY a single valid JSON object conforming to this JSON schema:\n"
                f"```json\n{schema_json}\n```\n\n"
                f"Input:\n{prompt}"
            )
        return (
            "Return ONLY a single valid JSON object conforming to this JSON schema:\n"
            f"```json\n{schema_json}\n```\n\n"
            f"Input:\n{prompt}"
        )
