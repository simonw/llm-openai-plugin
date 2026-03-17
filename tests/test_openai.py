import json
import llm
import os
from pydantic import BaseModel
import pytest
from types import SimpleNamespace

API_KEY = os.environ.get("PYTEST_OPENAI_API_KEY", None) or "badkey"


def test_plugin_is_installed():
    model_ids = [model.model_id for model in llm.get_models()]
    assert "openai/gpt-4o-mini" in model_ids


def make_response(
    model,
    *,
    prompt_text,
    response_text,
    response_id="resp_123",
    system=None,
    store=None,
):
    prompt = llm.Prompt(
        prompt_text,
        model=model,
        system=system,
        options=model.Options(store=store),
    )
    return SimpleNamespace(
        prompt=prompt,
        response_json={"id": response_id} if response_id else {},
        text_or_raise=lambda: response_text,
        tool_calls_or_raise=lambda: [],
    )


def test_latest_models_registered():
    model_ids = {model.model_id for model in llm.get_models()}
    expected = {
        "openai/gpt-4-turbo",
        "openai/o3-pro-2025-06-10",
        "openai/gpt-5-chat-latest",
        "openai/gpt-5.1-codex-max",
        "openai/gpt-5.2-codex",
        "openai/gpt-5.2-pro",
        "openai/gpt-5.3-codex",
        "openai/gpt-5.4",
        "openai/gpt-5.4-pro",
    }
    assert expected.issubset(model_ids)


def test_pro_models_disable_schema():
    assert llm.get_model("openai/gpt-5.4-pro").supports_schema is False
    assert llm.get_model("openai/gpt-5.2-pro").supports_schema is False


@pytest.mark.parametrize(
    "options",
    (
        {"max_output_tokens": 24},
        {"temperature": 0.5},
        {"top_p": 0.5},
        {"store": True},
        {"truncation": "auto"},
    ),
)
@pytest.mark.vcr
def test_options(options, snapshot, vcr):
    model = llm.get_model("openai/gpt-4o-mini")
    response = model.prompt("say hi", key=API_KEY, stream=False, **options)
    assert response.text() == snapshot
    # Was the option sent to the API?
    api_input = json.loads(vcr.requests[0].body)
    assert all(item in api_input.items() for item in options.items())
    usage = response.usage()
    assert usage.input == 27


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_async_model(snapshot):
    model = llm.get_async_model("openai/gpt-4o-mini")
    response = await model.prompt("say hi", key=API_KEY)
    output = await response.text()
    assert output == snapshot
    usage = await response.usage()
    assert usage.input == 27
    assert usage.output == 11


class Dog(BaseModel):
    name: str
    age: int
    bio: str


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_async_model_schema(snapshot):
    model = llm.get_async_model("openai/gpt-4o-mini")
    response = await model.prompt("invent a dog", key=API_KEY, schema=Dog)
    output = await response.text()
    assert json.loads(output) == snapshot


@pytest.mark.vcr
def test_tools(snapshot):
    model = llm.get_model("openai/gpt-5-mini")

    def simple_tool(number):
        "A simple tool"
        return "This is a simple tool, {}".format(number)

    chain_response = model.chain(
        "Call simple_tool passing 5",
        tools=[simple_tool],
        key=API_KEY
    )
    output = chain_response.text()
    assert output == snapshot


def test_instructions_in_kwargs():
    model = llm.get_model("openai/gpt-4o-mini")
    prompt = llm.Prompt(
        "say hi",
        model=model,
        system="You are a friendly assistant who speaks like a pirate",
        options=model.Options(),
    )
    kwargs = model._build_kwargs(prompt, conversation=None)

    assert kwargs["instructions"] == "You are a friendly assistant who speaks like a pirate"
    assert all(item.get("role") != "system" for item in kwargs["input"])


def test_reasoning_options_in_kwargs():
    model = llm.get_model("openai/gpt-5.4")
    prompt = llm.Prompt(
        "What is 2+2?",
        model=model,
        options=model.Options(reasoning_effort="xhigh", reasoning_summary="auto"),
    )
    kwargs = model._build_kwargs(prompt, conversation=None)

    assert kwargs["reasoning"] == {"effort": "xhigh", "summary": "auto"}


def test_web_search_options_in_kwargs():
    model = llm.get_model("openai/gpt-5.4")
    prompt = llm.Prompt(
        "Latest OpenAI news",
        model=model,
        options=model.Options(
            openai_tools="web_search",
            web_search_domains="openai.com,wikipedia.org",
            web_search_live=False,
            web_search_context_size="high",
            web_search_sources=True,
        ),
    )
    kwargs = model._build_kwargs(prompt, conversation=None)

    assert kwargs["tools"] == [
        {
            "type": "web_search",
            "filters": {"allowed_domains": ["openai.com", "wikipedia.org"]},
            "search_context_size": "high",
            "external_web_access": False,
        }
    ]
    assert kwargs["include"] == ["web_search_call.action.sources"]


def test_web_search_domains_limit():
    model = llm.get_model("openai/gpt-5.4")
    domains = ",".join(f"example{i}.com" for i in range(21))
    prompt = llm.Prompt(
        "Latest OpenAI news",
        model=model,
        options=model.Options(openai_tools="web_search", web_search_domains=domains),
    )

    with pytest.raises(ValueError, match="at most 20 domains"):
        model._build_kwargs(prompt, conversation=None)


def test_previous_response_id_in_kwargs():
    model = llm.get_model("openai/gpt-4o-mini")
    conversation = llm.Conversation(model=model)
    conversation.responses.append(
        make_response(
            model,
            prompt_text="What is 7+7?",
            response_text="14",
            response_id="resp_previous",
            system="Be concise",
        )
    )
    prompt = llm.Prompt(
        "Add 3 to that",
        model=model,
        system="Be concise",
        options=model.Options(),
    )
    kwargs = model._build_kwargs(prompt, conversation=conversation)

    assert kwargs["previous_response_id"] == "resp_previous"
    assert kwargs["input"] == [{"role": "user", "content": "Add 3 to that"}]
    assert "instructions" not in kwargs


def test_previous_response_id_clears_changed_system():
    model = llm.get_model("openai/gpt-4o-mini")
    conversation = llm.Conversation(model=model)
    conversation.responses.append(
        make_response(
            model,
            prompt_text="What is 7+7?",
            response_text="14",
            response_id="resp_previous",
            system="Be concise",
        )
    )
    prompt = llm.Prompt(
        "Explain the answer",
        model=model,
        options=model.Options(),
    )
    kwargs = model._build_kwargs(prompt, conversation=conversation)

    assert kwargs["previous_response_id"] == "resp_previous"
    assert kwargs["instructions"] == ""


def test_previous_response_id_disabled_for_store_false():
    model = llm.get_model("openai/gpt-4o-mini")
    conversation = llm.Conversation(model=model)
    conversation.responses.append(
        make_response(
            model,
            prompt_text="What is 8+8?",
            response_text="16",
            response_id="resp_previous",
        )
    )
    prompt = llm.Prompt(
        "Subtract 5",
        model=model,
        options=model.Options(store=False),
    )
    kwargs = model._build_kwargs(prompt, conversation=conversation)

    assert "previous_response_id" not in kwargs
    assert kwargs["input"] == [
        {"role": "user", "content": "What is 8+8?"},
        {"role": "assistant", "content": "16"},
        {"role": "user", "content": "Subtract 5"},
    ]


def test_previous_response_id_disabled_if_previous_response_was_not_stored():
    model = llm.get_model("openai/gpt-4o-mini")
    conversation = llm.Conversation(model=model)
    conversation.responses.append(
        make_response(
            model,
            prompt_text="What is 8+8?",
            response_text="16",
            response_id="resp_previous",
            store=False,
        )
    )
    prompt = llm.Prompt(
        "Subtract 5",
        model=model,
        options=model.Options(),
    )
    kwargs = model._build_kwargs(prompt, conversation=conversation)

    assert "previous_response_id" not in kwargs
