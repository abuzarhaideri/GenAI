"""The tools use the real model and data. Only the language model is replaced."""

import re

import pytest
from langchain_core.messages import AIMessage, ToolMessage

import agent
import ai_chat
from llm_provider import AIUnavailableError

HOUSE = {"rooms": 3, "property_type": "h", "regionname": "Northern Metropolitan"}


def call(name, args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "1"}])


@pytest.fixture
def language_model(monkeypatch):
    """Makes the language model give these answers in order."""

    def use(*answers):
        remaining = list(answers)
        seen = []

        def invoke(messages, tools):
            seen.append(messages)
            answer = remaining.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(agent, "invoke_with_tools", invoke)
        return seen

    return use


def price_in(text):
    return int(re.search(r"\$([\d,]+)", text).group(1).replace(",", ""))


def test_price_tool_uses_the_trained_model():
    small = price_in(agent.predict_property_price.invoke(HOUSE))
    large = price_in(agent.predict_property_price.invoke({**HOUSE, "rooms": 6}))
    assert 300_000 < small < large < 5_000_000


def test_price_tool_says_what_was_assumed():
    answer = agent.predict_property_price.invoke({**HOUSE, "bathroom": 2})
    assert "values of all of Melbourne were used: distance, car spaces" in answer
    assert "bathrooms" not in answer


def test_region_and_distance_come_from_the_suburb():
    house = {"rooms": 3, "property_type": "h"}
    answer = agent.predict_property_price.invoke({**house, "suburb": " richmond"})
    assert "(Richmond, Northern Metropolitan, 2.6 km from the city)" in answer
    # A wrong guess of the region does not matter.
    wrong = {**house, "suburb": "Richmond", "regionname": "Eastern Metropolitan"}
    assert price_in(agent.predict_property_price.invoke(wrong)) == price_in(answer)


def test_missing_details_are_typical_for_the_suburb():
    # 86 such houses were sold, for 1.36 million in the middle.
    house = {"rooms": 3, "property_type": "h", "suburb": "Richmond"}
    answer = agent.predict_property_price.invoke(house)
    assert "similar properties in the suburb" in answer
    assert 1_150_000 < price_in(answer) < 1_600_000


def test_unknown_or_missing_places_are_asked_for():
    house = {"rooms": 3, "property_type": "h"}
    unknown = agent.predict_property_price.invoke({**house, "suburb": "Atlantis"})
    assert "Ask the user for the region" in unknown
    assert "Ask the user for it" in agent.predict_property_price.invoke(house)


def test_statistics_cover_the_whole_region():
    answer = agent.get_market_statistics.invoke({"regionname": "Southern Metropolitan"})
    assert "4,695 sales" in answer


def test_report_search_finds_the_scores():
    answer = agent.search_knowledge_base.invoke({"query": "R2 score random forest"})
    assert "0.7710" in answer


def test_agent_calls_the_tool_and_passes_the_result_on(language_model):
    seen = language_model(
        call("predict_property_price", HOUSE), AIMessage(content="About a million.")
    )
    reply = ai_chat.chat_reply([{"role": "user", "content": "3 rooms, north?"}])
    assert reply == ("About a million.", ["predict_property_price"])
    result = seen[1][-1]
    assert isinstance(result, ToolMessage)
    assert result.content == agent.predict_property_price.invoke(HOUSE)


def test_answer_without_a_tool(language_model):
    language_model(AIMessage(content="Which region?"))
    reply = ai_chat.chat_reply([{"role": "user", "content": "A house?"}])
    assert reply == ("Which region?", [])


def test_tool_result_is_shown_when_the_language_model_is_busy(language_model):
    language_model(call("predict_property_price", HOUSE), AIUnavailableError("busy"))
    reply = ai_chat.chat_reply([{"role": "user", "content": "3 rooms, north?"}])
    assert reply.text == agent.predict_property_price.invoke(HOUSE)


def test_busy_before_any_result_is_an_error(language_model):
    language_model(AIUnavailableError("busy"))
    with pytest.raises(AIUnavailableError):
        ai_chat.chat_reply([{"role": "user", "content": "Hello"}])


def test_a_made_up_price_is_sent_back_for_correction(language_model):
    seen = language_model(
        AIMessage(content="It costs $650,000."),
        call("get_market_statistics", {"regionname": "Eastern Metropolitan"}),
        AIMessage(content="On average $1,104,080."),
    )
    reply = ai_chat.chat_reply([{"role": "user", "content": "Average in the east?"}])
    assert reply == ("On average $1,104,080.", ["get_market_statistics"])
    assert seen[1][-1] == agent.CORRECTION


def test_a_price_made_up_twice_is_never_shown(language_model):
    language_model(AIMessage(content="$650,000"), AIMessage(content="About $700,000."))
    reply = ai_chat.chat_reply([{"role": "user", "content": "Average in the east?"}])
    assert "$" not in reply.text


def test_an_earlier_price_may_be_repeated(language_model):
    language_model(AIMessage(content="Yes, $900,000, based on sales up to 2017."))
    history = [
        {"role": "user", "content": "Price?"},
        {"role": "assistant", "content": "Estimated price: $900,000 AUD."},
        {"role": "user", "content": "In Australian dollars?"},
    ]
    assert "$900,000" in ai_chat.chat_reply(history).text


def test_without_a_key_the_chat_says_so(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(AIUnavailableError, match="GROQ_API_KEY is missing"):
        ai_chat.chat_reply([{"role": "user", "content": "Hello"}])
