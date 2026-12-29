"""
ai_chat.py
==========
Connects the chat in app.py to the LangGraph agent in agent.py.
"""

from functools import lru_cache
from typing import List, NamedTuple

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from agent import build_langgraph_agent

MAX_HISTORY = 12
# One question normally needs two steps per tool. This stops an agent going in circles.
MAX_STEPS = 12


class ChatReply(NamedTuple):
    text: str
    tools_used: List[str]


@lru_cache(maxsize=1)
def _agent():
    return build_langgraph_agent()


def _to_messages(history: List[dict]) -> List[AnyMessage]:
    kinds = {"user": HumanMessage, "assistant": AIMessage}
    return [
        kinds[item["role"]](content=item["content"])
        for item in history[-MAX_HISTORY:]
        if item.get("role") in kinds and item.get("content")
    ]


def chat_reply(history: List[dict]) -> ChatReply:
    """Answer the last message of the history, and say which tools were used for it."""
    messages = _to_messages(history)
    result = _agent().invoke({"messages": messages}, {"recursion_limit": MAX_STEPS})
    new_messages = result["messages"][len(messages) :]
    tools_used = [m.name for m in new_messages if isinstance(m, ToolMessage)]
    text = str(new_messages[-1].content).strip()
    return ChatReply(
        text or "Sorry, I have no answer to that. Please ask in another way.",
        list(dict.fromkeys(tools_used)),
    )
