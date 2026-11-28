"""OpenAI-compatible LLM backend adapter.

Supports OpenAI, MiniMax, and any other OpenAI-compatible API.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

import httpx

from ai_news_podcast.business.pipeline.llm_backends.base_service import LLMBackend

logger = logging.getLogger(__name__)


class EmptyResponseError(ValueError):
    """模型返回空/过短内容（多为推理模型思考 token 耗尽），重试无益。"""


# 短输出场景允许的最小长度。原实现一律要求 >=10 字符，把「值得」「是」这类
# 正常的两字判定当成空响应判失败——实测 judge/分类类调用因此必然降级。
SHORT_OUTPUT_MIN_CHARS = 2


def _validate_llm_text(t: str, *, min_chars: int = 10) -> None:
    """过滤后内容为空/过短则抛 EmptyResponseError。

    ``min_chars`` 由调用方按场景给出：长文本 Stage 用默认 10（防截断），
    短判定类调用传 ``SHORT_OUTPUT_MIN_CHARS``。
    """
    if not t or len(t) < max(1, min_chars):
        raise EmptyResponseError(f"LLM 返回过滤后内容为空或过短 ({len(t)} 字符)")


class OpenAILLMBackend(LLMBackend):
    """OpenAI-compatible LLM backend."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def call(self, prompt: str) -> str | None:
        """Call the LLM via OpenAI-compatible API."""
        try:
            from openai import OpenAI
        except ImportError:  # pragma: no cover
            logger.exception("缺少 openai 库，请运行 uv pip install openai")
            return None

        env_key_name = self.config.get("api_key_env", "OPENAI_API_KEY")
        api_key = os.environ.get(env_key_name, "").strip()

        if not api_key:
            logger.error("未找到对应的环境变量 %s 用于 API 鉴权。请在 .env 中设置。", env_key_name)
            return None

        model_name = self.config.get("model", "deepseek-chat")
        base_url = self.config.get("base_url")
        timeout = self.config.get("timeout", 60)

        # max_retries=0：重试由下面的循环统一负责。否则 SDK 自己再重试 2 次，
        # 叠加本循环 3 次 = 单次调用最长 timeout×3×3（stage6 600s → 最坏 90 分钟）。
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)

        max_retries = int(self.config.get("max_retries", 3) or 3)
        for attempt in range(max_retries):
            try:
                logger.info(
                    "发起 LLM 调用 (模型: %s, 节点: %s)",
                    model_name,
                    base_url or "官方 OpenAI",
                )
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.config.get("temperature", 0.7),
                    max_tokens=self.config.get("max_output_tokens", 2048),
                )

                raw_text = response.choices[0].message.content
                if not raw_text:
                    logger.warning(
                        "LLM 返回空内容（可能是思考 token 耗尽 max_output_tokens）；"
                        "finish_reason=%s",
                        getattr(response.choices[0], "finish_reason", None),
                    )
                if raw_text:
                    # 过滤 MiniMax M3/DeepSeek 等推理模型返回的思考链内容
                    text = re.sub(r"\s*<thinking>.*?</thinking>\s*", "", raw_text, flags=re.DOTALL)
                    text = re.sub(r"\s*<think>.*?</think>\s*", "", text, flags=re.DOTALL)
                    text = re.sub(r"\s*[^\w\s]*thinking[^\w\s]*\s*", "", text, flags=re.DOTALL)
                    text = re.sub(r"\s*[^\w\s]*think[^\w\s]*\s*", "", text, flags=re.DOTALL)
                    text = text.strip()

                    # 如果去除 <think> 标签后内容为空或被思考链吞没，尝试直接从原始返回中恢复 [Host A]/[Host B] 对白
                    if not text or len(text) < 10:
                        host_match = re.search(
                            r"(\[Host\s*[AB]\].*)", raw_text, re.DOTALL | re.IGNORECASE
                        )
                        if host_match:
                            text = host_match.group(1).strip()
                            logger.info("从思考链或未闭合标签中自动找回对白: %d 字符", len(text))

                    _validate_llm_text(text, min_chars=int(self.config.get("min_output_chars", 10)))
                    try:
                        from ai_news_podcast.business.pipeline.llm_usage_service import (
                            record_usage,
                        )

                        usage = getattr(response, "usage", None)
                        if usage is not None:
                            record_usage(
                                str(model_name),
                                prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                                completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                            )
                    except Exception:  # 用量统计绝不能影响主流程
                        logger.debug("记录 LLM usage 失败", exc_info=True)
                    logger.info("LLM 调用成功，返回 %d 字符", len(text))
                    return text

            except (httpx.HTTPError, json.JSONDecodeError, OSError, ValueError, RuntimeError) as e:
                logger.warning("LLM 调用失败 (第 %d 次重试): %s", attempt + 1, e)
                # 空输出/内容太短是模型侧的确定性结果，重试只会白等（每次 timeout 起步）；
                # 只有真正的传输类错误才值得退避重试。
                if not isinstance(e, EmptyResponseError):
                    time.sleep((attempt + 1) * 2)
            except Exception as e:
                # OpenAI SDK 的 APITimeoutError / RateLimitError / APIStatusError 不是
                # httpx.HTTPError 子类；不兜住会让 writer/TTS 直接崩掉，而不是降级 fallback。
                logger.warning(
                    "LLM 调用异常 (第 %d 次重试, %s): %s",
                    attempt + 1,
                    type(e).__name__,
                    e,
                )
                time.sleep((attempt + 1) * 2)

        logger.error("LLM 连续 %d 次调用失败，返回 None 交由上层降级", max_retries)
        return None
