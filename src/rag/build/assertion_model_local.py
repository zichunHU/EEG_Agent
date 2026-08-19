"""OpenAI-compatible adapter for a locally hosted assertion model."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import yaml

from rag.build.assertion_model_base import AssertionSupplementRequest
from rag.config import RagSettings
from rag.models import ErrorCode, RagError


class LocalAssertionModelBackend:
    """Submit only coverage gaps and return passage-keyed raw candidates."""

    def __init__(self, settings: RagSettings) -> None:
        self.settings = settings
        template_path = Path(__file__).resolve().parents[1] / "resources" / "assertion_templates.yaml"
        self.templates: dict[str, Any] = yaml.safe_load(
            template_path.read_text(encoding="utf-8")
        ) or {}
        self._client: httpx.AsyncClient | None = None
        self._client_lock = asyncio.Lock()
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._model_lock = asyncio.Lock()

    @property
    def version(self) -> str:
        return self.settings.assertion_model_path or self.settings.extraction_model

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._tokenizer = None
        self._model = None

    async def extract_batch(
        self, requests: list[AssertionSupplementRequest]
    ) -> dict[str, list[dict[str, Any]]]:
        if not requests:
            return {}
        if self.settings.assertion_model_backend == "transformers_local":
            return await self._extract_transformers(requests)
        endpoint = self._completion_endpoint(
            self.settings.assertion_model_endpoint or self.settings.extraction_endpoint
        )
        if not endpoint:
            raise RagError(
                ErrorCode.EXTRACTION_FAILED,
                "local assertion model endpoint is not configured",
                retryable=True,
            )
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if self.settings.extraction_api_key:
            headers["Authorization"] = (
                f"Bearer {self.settings.extraction_api_key.get_secret_value()}"
            )
        relations = self.templates.get("relations") or {}
        prompt = {
            "task": "Supplement missing grounded EEG/ERP/TFR/tool assertions.",
            "passages": [request.model_dump(mode="json") for request in requests],
            "allowed_predicates": sorted(relations),
            "rules": [
                "Return valid JSON only with a results array and one row per passage_id.",
                "Every assertion must contain the exact keys subject, predicate, object, and evidence_text.",
                "Use predicate, not relation or relation_type; use object, not target or value.",
                "Use evidence_text, not evidence, quote, or source_text; use extraction_confidence, not confidence.",
                "Only extract missing_predicates or improve incomplete qualifiers.",
                "Copy evidence_text verbatim from passage_text; do not normalize spaces, quotes, dashes, punctuation, or capitalization.",
                "Before returning a candidate, verify that passage_text contains evidence_text as one continuous substring.",
                "Use at most three adjacent sentences as evidence.",
                "Use only allowed_predicates and satisfy every required or required_any qualifier in the matching relation schema.",
                "When subject or object names an ERP component or frequency band, also set erp_component_or_band.",
                "When subject or object names a measurement, also set measurement.",
                "claim_context must be one of result, background, method, recommendation, limitation, or hypothesis.",
                "modality must be one of ERP, EEG, TFR, connectivity, tool, mixed, or null.",
                "Use only literal qualifier values supported by evidence_text; omit unsupported optional qualifiers instead of guessing.",
                "If a passage has no valid missing assertion, return that passage_id with an empty assertions array.",
                "Do not infer anatomy, component identity, significance, causality, or direction.",
                "Use hypothesis for expected, hypothesized, predicted, or anticipated effects.",
                "Use observed_over, not localized_to, for electrode or scalp distributions.",
                "Do not turn scalp topography into a cortical source.",
                "Preserve negation and uncertainty; never invent numerical statistics.",
            ],
            "output_example": {
                "results": [
                    {
                        "passage_id": "exact_input_passage_id",
                        "assertions": [
                            {
                                "subject": "P300",
                                "predicate": "occurs_within",
                                "object": "300-500 ms",
                                "evidence_text": (
                                    "The P300 response occurred between 300 and 500 ms."
                                ),
                                "erp_component_or_band": "P300",
                                "time_window": "300-500 ms",
                                "direction": "none",
                                "claim_context": "result",
                                "modality": "ERP",
                                "extraction_confidence": 0.85,
                            }
                        ],
                    }
                ]
            },
            "schema": self.templates,
        }
        request_body: dict[str, Any] = {
            "model": self.version,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict scientific evidence extractor. Return JSON only and "
                        "never add facts not explicitly present in the matching passage."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(prompt, ensure_ascii=False, separators=(",", ":")),
                },
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
            "max_completion_tokens": self.settings.assertion_model_max_output_tokens,
        }
        if "qwen" in self.version.casefold() or "maas.aliyuncs.com" in endpoint.casefold():
            request_body["enable_thinking"] = self.settings.assertion_model_enable_thinking

        expected_ids = {request.passage_id for request in requests}
        last_error: Exception | None = None
        client = await self._get_client()
        for attempt in range(1, self.settings.extraction_retries + 1):
            try:
                response = await client.post(endpoint, headers=headers, json=request_body)
                response.raise_for_status()
                return self._parse_response(response.json(), expected_ids)
            except (httpx.HTTPError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self.settings.extraction_retries:
                    await asyncio.sleep(min(2 ** (attempt - 1), 8))
        raise RagError(
            ErrorCode.EXTRACTION_FAILED,
            f"local assertion model request failed: {type(last_error).__name__}: {last_error}",
            retryable=True,
        ) from last_error

    async def _extract_transformers(
        self, requests: list[AssertionSupplementRequest]
    ) -> dict[str, list[dict[str, Any]]]:
        tokenizer, model = await self._get_transformers_model()
        expected_ids = {request.passage_id for request in requests}
        prompt = json.dumps(
            {
                "task": "Supplement only missing grounded assertions.",
                "passages": [request.model_dump(mode="json") for request in requests],
                "schema": self.templates,
                "rules": [
                    "Return JSON only with a results array and one row per passage_id.",
                    "Every assertion must contain the exact keys subject, predicate, object, and evidence_text.",
                    "Use predicate, not relation or relation_type; use object, not target or value.",
                    "Use evidence_text, not evidence, quote, or source_text; use extraction_confidence, not confidence.",
                    "Copy evidence_text verbatim from passage_text without changing whitespace, punctuation, quotes, or dashes.",
                    "Use only allowed predicates and provide every required qualifier.",
                    "When subject or object names an ERP component or frequency band, also set erp_component_or_band.",
                    "When subject or object names a measurement, also set measurement.",
                    "claim_context must be one of result, background, method, recommendation, limitation, or hypothesis.",
                    "modality must be one of ERP, EEG, TFR, connectivity, tool, mixed, or null.",
                    "Return an empty assertions array when no fully grounded assertion exists.",
                    "Never infer anatomy, statistics, significance, causality, or direction.",
                ],
                "output_example": {
                    "results": [
                        {
                            "passage_id": "exact_input_passage_id",
                            "assertions": [
                                {
                                    "subject": "P300",
                                    "predicate": "occurs_within",
                                    "object": "300-500 ms",
                                    "evidence_text": (
                                        "The P300 response occurred between 300 and 500 ms."
                                    ),
                                    "erp_component_or_band": "P300",
                                    "time_window": "300-500 ms",
                                    "direction": "none",
                                    "claim_context": "result",
                                    "modality": "ERP",
                                    "extraction_confidence": 0.85,
                                }
                            ],
                        }
                    ]
                },
            },
            ensure_ascii=False,
        )

        def generate() -> str:
            try:
                import torch
            except ModuleNotFoundError as exc:
                raise RagError(
                    ErrorCode.DEPENDENCY_MISSING,
                    "torch is required for transformers_local assertion extraction",
                ) from exc
            messages = [
                {
                    "role": "system",
                    "content": "Return strict grounded assertion JSON only.",
                },
                {"role": "user", "content": prompt},
            ]
            if hasattr(tokenizer, "apply_chat_template"):
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                rendered = messages[0]["content"] + "\n" + prompt
            inputs = tokenizer(
                rendered,
                return_tensors="pt",
                truncation=True,
                max_length=min(
                    8192,
                    max(512, self.settings.assertion_model_max_input_chars // 2),
                ),
            )
            device = next(model.parameters()).device
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=self.settings.assertion_model_max_output_tokens,
                    do_sample=False,
                )
            generated = output[0][inputs["input_ids"].shape[1] :]
            return tokenizer.decode(generated, skip_special_tokens=True)

        try:
            text = await asyncio.to_thread(generate)
            payload = json.loads(self._strip_json_fence(text))
            return self._parse_response(payload, expected_ids)
        except RagError:
            raise
        except (RuntimeError, OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise RagError(
                ErrorCode.EXTRACTION_FAILED,
                f"transformers_local assertion extraction failed: {type(exc).__name__}: {exc}",
                retryable=isinstance(exc, RuntimeError),
            ) from exc

    async def _get_transformers_model(self) -> tuple[Any, Any]:
        if self._tokenizer is not None and self._model is not None:
            return self._tokenizer, self._model
        async with self._model_lock:
            if self._tokenizer is not None and self._model is not None:
                return self._tokenizer, self._model
            model_path = self.settings.assertion_model_path
            if not model_path:
                raise RagError(
                    ErrorCode.CONFIG_MISSING,
                    "assertion_model_path is required for transformers_local",
                )
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ModuleNotFoundError as exc:
                raise RagError(
                    ErrorCode.DEPENDENCY_MISSING,
                    "transformers is required for transformers_local assertion extraction",
                ) from exc

            def load() -> tuple[Any, Any]:
                try:
                    import torch
                except ModuleNotFoundError as exc:
                    raise RagError(
                        ErrorCode.DEPENDENCY_MISSING,
                        "torch is required for transformers_local assertion extraction",
                    ) from exc
                tokenizer = AutoTokenizer.from_pretrained(model_path)
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype="auto",
                )
                requested_device = self.settings.assertion_model_device
                device = (
                    requested_device
                    if not requested_device.startswith("cuda") or torch.cuda.is_available()
                    else "cpu"
                )
                model.to(device)
                model.eval()
                return tokenizer, model

            try:
                self._tokenizer, self._model = await asyncio.to_thread(load)
            except (RuntimeError, OSError, ValueError, TypeError) as exc:
                raise RagError(
                    ErrorCode.EXTRACTION_FAILED,
                    f"failed to load assertion model from {model_path}",
                    retryable=True,
                ) from exc
            return self._tokenizer, self._model

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is not None and not self._client.is_closed:
            return self._client
        async with self._client_lock:
            if self._client is None or self._client.is_closed:
                maximum = max(4, self.settings.extraction_workers * 2)
                self._client = httpx.AsyncClient(
                    timeout=httpx.Timeout(self.settings.extraction_timeout_seconds),
                    limits=httpx.Limits(
                        max_connections=maximum,
                        max_keepalive_connections=maximum,
                    ),
                )
        return self._client

    @classmethod
    def _parse_response(
        cls, payload: Any, expected_ids: set[str]
    ) -> dict[str, list[dict[str, Any]]]:
        content: Any = payload
        if isinstance(payload, dict) and "choices" in payload:
            choices = payload.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("assertion response has no choices")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise ValueError("assertion response choice is invalid")
            if str(choice.get("finish_reason") or "") == "length":
                raise ValueError("assertion response was truncated")
            content = (choice.get("message") or {}).get("content")
        if isinstance(content, str):
            content = json.loads(cls._strip_json_fence(content))
        if not isinstance(content, dict):
            raise ValueError("assertion response is not a JSON object")
        rows = content.get("results")
        if rows is None and len(expected_ids) == 1 and isinstance(content.get("assertions"), list):
            rows = [{"passage_id": next(iter(expected_ids)), "assertions": content["assertions"]}]
        if not isinstance(rows, list):
            raise ValueError("assertion response results is not a list")
        result = {passage_id: [] for passage_id in expected_ids}
        observed: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("assertion response row is invalid")
            passage_id = str(row.get("passage_id") or "").strip()
            if passage_id not in expected_ids:
                raise ValueError(f"unexpected passage_id: {passage_id}")
            assertions = row.get("assertions", [])
            if not isinstance(assertions, list):
                raise ValueError(f"assertions is not a list: {passage_id}")
            observed.add(passage_id)
            result[passage_id] = [item for item in assertions if isinstance(item, dict)]
        missing = expected_ids - observed
        if missing:
            raise ValueError("missing passage IDs: " + ", ".join(sorted(missing)))
        return result

    @staticmethod
    def _completion_endpoint(value: str | None) -> str | None:
        if not value:
            return None
        endpoint = value.rstrip("/")
        path = urlparse(endpoint).path
        if path.endswith("/chat/completions"):
            return endpoint
        if path.endswith("/v1") or path.endswith("/compatible-mode/v1"):
            return f"{endpoint}/chat/completions"
        return endpoint

    @staticmethod
    def _strip_json_fence(value: str) -> str:
        stripped = value.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.I)
            stripped = re.sub(r"\s*```$", "", stripped)
        if not stripped:
            raise ValueError("assertion response content is blank")
        return stripped
