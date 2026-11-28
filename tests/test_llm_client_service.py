"""Tests for llm_client.py — call_llm with mocked OpenAI client."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

from ai_news_podcast.business.pipeline.llm_client_service import call_llm


class FakeCompletion:
    def __init__(self, content: str | None):
        self.choices = [MagicMock(message=MagicMock(content=content))]


class FakeChatCompletions:
    def __init__(self, content: str | None):
        self._content = content

    def create(self, **kwargs: Any) -> FakeCompletion:
        return FakeCompletion(self._content)


class FakeChat:
    def __init__(self, content: str | None):
        self.completions = FakeChatCompletions(content)


class FakeOpenAI:
    def __init__(self, *, api_key: str, base_url: str | None, timeout: int, max_retries: int = 0):
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.chat = FakeChat("Generated content")


class FakeOpenAIEmpty:
    def __init__(self, **kwargs: Any):
        self.chat = FakeChat(None)


class FakeOpenAIFailing:
    def __init__(self, **kwargs: Any):
        pass

    @property
    def chat(self):
        raise RuntimeError("API down")


class TestCallLlm:
    def test_success(self, monkeypatch) -> None:
        monkeypatch.setenv("FAKE_KEY", "sk-test")

        fake_openai_module = MagicMock()
        fake_openai_module.OpenAI = FakeOpenAI

        with patch.dict("sys.modules", {"openai": fake_openai_module}):
            result = call_llm("prompt", {"api_key_env": "FAKE_KEY", "model": "test"})
        assert result == "Generated content"

    def test_empty_content_returns_none(self, monkeypatch) -> None:
        monkeypatch.setenv("FAKE_KEY", "sk-test")

        fake_openai_module = MagicMock()
        fake_openai_module.OpenAI = FakeOpenAIEmpty

        with patch.dict("sys.modules", {"openai": fake_openai_module}):
            result = call_llm("prompt", {"api_key_env": "FAKE_KEY", "model": "test"})
        assert result is None

    def test_retries_then_returns_none(self, monkeypatch) -> None:
        monkeypatch.setenv("FAKE_KEY", "sk-test")

        fake_openai_module = MagicMock()
        fake_openai_module.OpenAI = FakeOpenAIFailing

        with (
            patch.dict("sys.modules", {"openai": fake_openai_module}),
            patch("time.sleep"),
        ):  # speed up retries
            result = call_llm("prompt", {"api_key_env": "FAKE_KEY", "model": "test"})
        assert result is None

    def test_missing_api_key_returns_none(self, monkeypatch) -> None:
        monkeypatch.delenv("MISSING_KEY", raising=False)

        fake_openai_module = MagicMock()
        fake_openai_module.OpenAI = FakeOpenAI

        with patch.dict("sys.modules", {"openai": fake_openai_module}):
            result = call_llm("prompt", {"api_key_env": "MISSING_KEY"})
        assert result is None

    def test_uses_base_url_and_model(self, monkeypatch) -> None:
        monkeypatch.setenv("FAKE_KEY", "sk-test")

        captured: dict[str, Any] = {}

        class CapturingOpenAI(FakeOpenAI):
            def __init__(
                self,
                *,
                api_key: str,
                base_url: str | None,
                timeout: int,
                max_retries: int = 0,
            ):
                captured["api_key"] = api_key
                captured["base_url"] = base_url
                captured["timeout"] = timeout
                captured["max_retries"] = max_retries
                self.chat = FakeChat("ok")

        fake_openai_module = MagicMock()
        fake_openai_module.OpenAI = CapturingOpenAI

        with patch.dict("sys.modules", {"openai": fake_openai_module}):
            call_llm(
                "prompt",
                {
                    "api_key_env": "FAKE_KEY",
                    "model": "custom-model",
                    "base_url": "https://custom.api/v1",
                    "timeout": 30,
                },
            )
        assert captured["base_url"] == "https://custom.api/v1"
        assert captured["timeout"] == 30


class BoomError(Exception):
    """模拟 OpenAI SDK 的 APITimeoutError / RateLimitError：不是 httpx.HTTPError 子类。"""


class FakeOpenAIBoom:
    def __init__(self, **kwargs: Any):
        pass

    @property
    def chat(self):
        raise BoomError("rate limited")


def test_sdk_exception_falls_back_to_none(monkeypatch) -> None:
    """SDK 级异常（429/timeout/400）必须被兜住并返回 None，让上层降级而不是崩 job。"""
    monkeypatch.setenv("FAKE_KEY", "sk-test")
    fake_openai_module = MagicMock()
    fake_openai_module.OpenAI = FakeOpenAIBoom

    with (
        patch.dict("sys.modules", {"openai": fake_openai_module}),
        patch("time.sleep"),
    ):
        result = call_llm("prompt", {"api_key_env": "FAKE_KEY", "model": "test"})
    assert result is None
