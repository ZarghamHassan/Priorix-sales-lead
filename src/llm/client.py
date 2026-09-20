"""LLM provider abstraction. Keys come from the environment, never from source."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.config import (
    ENV_FILE,
    LLM_MAX_RETRIES,
    LLM_MODE_DEFAULT,
    LLM_MODEL_DEFAULT,
    LLM_PROVIDER_DEFAULT,
    LLM_TEMPERATURE,
    ROOT_DIR,
)


class LLMError(RuntimeError):
    pass


class LLMConfigError(LLMError):
    pass


class LLMResponseError(LLMError):
    pass


def _load_env_file() -> None:
    path = ENV_FILE if ENV_FILE.exists() else ROOT_DIR / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class LLMSettings:
    mode: str
    provider: str
    api_key: str | None
    model: str
    temperature: float
    max_retries: int

    @classmethod
    def from_env(cls) -> "LLMSettings":
        _load_env_file()
        mode = os.environ.get("LLM_MODE", LLM_MODE_DEFAULT).strip().lower() or LLM_MODE_DEFAULT
        provider = os.environ.get("LLM_PROVIDER", LLM_PROVIDER_DEFAULT).strip().lower() or LLM_PROVIDER_DEFAULT
        key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        if key is not None:
            key = key.strip() or None
        model = os.environ.get("OPENAI_MODEL", LLM_MODEL_DEFAULT).strip() or LLM_MODEL_DEFAULT
        return cls(
            mode=mode,
            provider=provider,
            api_key=key,
            model=model,
            temperature=LLM_TEMPERATURE,
            max_retries=LLM_MAX_RETRIES,
        )


class LLMClient(Protocol):
    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        ...


def _extract_json_object(text: str) -> dict[str, Any]:
    blob = text.strip()
    if blob.startswith("```"):
        blob = blob.strip("`")
        if blob.lower().startswith("json"):
            blob = blob[4:]
        blob = blob.strip()
    try:
        parsed = json.loads(blob)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(f"LLM returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMResponseError("LLM JSON root must be an object")
    return parsed


class OpenAIClient:
    """OpenAI Chat Completions with JSON object responses."""

    def __init__(self, settings: LLMSettings):
        if not settings.api_key:
            raise LLMConfigError(
                "LLM_MODE=live requires OPENAI_API_KEY (or LLM_API_KEY). "
                "Copy .env.example to .env or export the variable. "
                "Use LLM_MODE=mock for local tests."
            )
        self._settings = settings

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        last_error: Exception | None = None
        for _attempt in range(self._settings.max_retries + 1):
            try:
                text = self._post(system, user)
                return _extract_json_object(text)
            except LLMResponseError as exc:
                last_error = exc
        raise LLMResponseError(f"LLM did not return valid JSON after retries: {last_error}")

    def _post(self, system: str, user: str) -> str:
        body = json.dumps(
            {
                "model": self._settings.model,
                "temperature": self._settings.temperature,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        ).encode("utf-8")
        request = Request(
            "https://api.openai.com/v1/chat/completions",
            data=body,
            method="POST",
        )
        request.add_header("Content-Type", "application/json")
        request.add_header("Authorization", f"Bearer {self._settings.api_key}")
        try:
            with urlopen(request, timeout=45) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            # Do not include response body if it might echo auth issues with headers.
            raise LLMError(f"OpenAI HTTP error {exc.code}") from None
        except URLError as exc:
            raise LLMError("OpenAI request failed (network).") from exc
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError("Unexpected OpenAI response shape") from exc


class ScriptedClient:
    """Test double that returns queued payloads or raw strings."""

    def __init__(self, responses: list[Any]):
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        self.calls.append((system, user))
        if not self.responses:
            raise LLMResponseError("ScriptedClient has no responses left")
        item = self.responses.pop(0)
        if isinstance(item, dict):
            return item
        if isinstance(item, str):
            return _extract_json_object(item)
        raise LLMResponseError("ScriptedClient payload must be dict or JSON string")


def get_client(settings: LLMSettings | None = None) -> LLMClient:
    cfg = settings or LLMSettings.from_env()
    if cfg.mode in {"mock", "test"}:
        from src.llm.mock import MockLLM

        return MockLLM()
    if cfg.mode != "live":
        raise LLMConfigError(f"Unknown LLM_MODE {cfg.mode!r}. Use mock or live.")
    if cfg.provider != "openai":
        raise LLMConfigError(
            f"Unsupported LLM_PROVIDER {cfg.provider!r}. "
            "This build supports openai (live) or LLM_MODE=mock."
        )
    return OpenAIClient(cfg)
