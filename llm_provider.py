"""
llm_provider.py
===============
The language models behind the agent. They are tried in order:

1. Groq, when GROQ_API_KEY is set (free key: https://console.groq.com/keys)
2. OpenRouter, when OPENROUTER_API_KEY is set

Services without a key were tried too. They called the wrong tools and made up prices.
"""

import os
from typing import List, Optional, Sequence

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

GROQ_URL = "https://api.groq.com/openai/v1"
# Each model has its own daily limit, so the second one takes over when the first is used up.
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
OPENROUTER_URL = "https://openrouter.ai/api/v1"


class AIUnavailableError(RuntimeError):
    """No language model answered, or none is set up."""


def _key(name: str) -> Optional[str]:
    value = (os.getenv(name) or "").strip()
    return None if not value or value.startswith("your_") else value


def _model(name: str, url: str, key: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=name,
        base_url=url,
        api_key=key,
        temperature=0.2,
        timeout=45,
        # The next model is a better choice than waiting for a busy one.
        max_retries=0,
    )


def available_models() -> List[ChatOpenAI]:
    models = []
    if key := _key("GROQ_API_KEY"):
        models += [_model(name, GROQ_URL, key) for name in GROQ_MODELS]
    if key := _key("OPENROUTER_API_KEY"):
        name = os.getenv("OPENROUTER_MODEL") or "openai/gpt-4o-mini"
        models.append(_model(name, OPENROUTER_URL, key))
    return models


def invoke_with_tools(messages: Sequence[BaseMessage], tools: Sequence) -> BaseMessage:
    """Ask the first model that answers. The answer may be a request to call a tool."""
    models = available_models()
    if not models:
        raise AIUnavailableError(
            "The AI agent is not set up: GROQ_API_KEY is missing. "
            "The manual prediction works without it."
        )
    last_error = None
    for model in models:
        try:
            return model.bind_tools(list(tools)).invoke(list(messages))
        except Exception as error:
            last_error = error
    raise AIUnavailableError(
        "The AI service is busy. Please try again in a minute."
    ) from last_error
