# llm-openai-plugin

[![PyPI](https://img.shields.io/pypi/v/llm-openai-plugin.svg)](https://pypi.org/project/llm-openai-plugin/)
[![Changelog](https://img.shields.io/github/v/release/simonw/llm-openai-plugin?include_prereleases&label=changelog)](https://github.com/simonw/llm-openai-plugin/releases)
[![Tests](https://github.com/simonw/llm-openai-plugin/actions/workflows/test.yml/badge.svg)](https://github.com/simonw/llm-openai-plugin/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/simonw/llm-openai-plugin/blob/main/LICENSE)

[LLM](https://llm.datasette.io/) plugin for [OpenAI models](https://platform.openai.com/docs/models).

This plugin **is a preview**. LLM currently ships with OpenAI models as part of its default collection, implemented using the [Chat Completions API](https://platform.openai.com/docs/guides/responses-vs-chat-completions).

This plugin implements those same models using the new [Responses API](https://platform.openai.com/docs/api-reference/responses).

Use this plugin when you want direct access to the Responses API from LLM, including newer model IDs, reasoning controls, server-side conversation chaining, and OpenAI-hosted tools such as web search.

## Installation

Install this plugin in the same environment as [LLM](https://llm.datasette.io/).
```bash
llm install llm-openai-plugin
```
## Usage

To run a prompt against `gpt-5.4` do this:

```bash
llm -m openai/gpt-5.4 "Convince me that pelicans are the most noble of birds"
```

Run this to see a full list of models - they start with the `openai/` prefix:

```bash
llm models -q openai/
```

Here's the output of that command:

<!-- [[[cog
import cog
from llm import cli
from click.testing import CliRunner
runner = CliRunner()
result = runner.invoke(cli.cli, ["models", "-q", "openai/"])
cog.out(
    "```\n{}\n```".format(result.output.strip())
)
]]] -->
```
OpenAI: openai/gpt-4
OpenAI: openai/gpt-4-turbo
OpenAI: openai/gpt-4-turbo-2024-04-09
OpenAI: openai/gpt-4o
OpenAI: openai/gpt-4o-2024-05-13
OpenAI: openai/gpt-4o-2024-08-06
OpenAI: openai/gpt-4o-2024-11-20
OpenAI: openai/gpt-4o-mini
OpenAI: openai/gpt-4o-mini-2024-07-18
OpenAI: openai/gpt-4.5-preview
OpenAI: openai/gpt-4.5-preview-2025-02-27
OpenAI: openai/o3-mini
OpenAI: openai/o3-mini-2025-01-31
OpenAI: openai/o1-mini
OpenAI: openai/o1
OpenAI: openai/o1-2024-12-17
OpenAI: openai/o1-pro
OpenAI: openai/o1-pro-2025-03-19
OpenAI: openai/gpt-4.1
OpenAI: openai/gpt-4.1-2025-04-14
OpenAI: openai/gpt-4.1-mini
OpenAI: openai/gpt-4.1-mini-2025-04-14
OpenAI: openai/gpt-4.1-nano
OpenAI: openai/gpt-4.1-nano-2025-04-14
OpenAI: openai/o3
OpenAI: openai/o3-2025-04-16
OpenAI: openai/o3-streaming
OpenAI: openai/o3-2025-04-16-streaming
OpenAI: openai/o4-mini
OpenAI: openai/o4-mini-2025-04-16
OpenAI: openai/codex-mini-latest
OpenAI: openai/o3-pro
OpenAI: openai/o3-pro-2025-06-10
OpenAI: openai/gpt-5
OpenAI: openai/gpt-5-chat-latest
OpenAI: openai/gpt-5-mini
OpenAI: openai/gpt-5-nano
OpenAI: openai/gpt-5-2025-08-07
OpenAI: openai/gpt-5-mini-2025-08-07
OpenAI: openai/gpt-5-nano-2025-08-07
OpenAI: openai/gpt-5-codex
OpenAI: openai/gpt-5-pro
OpenAI: openai/gpt-5-pro-2025-10-06
OpenAI: openai/gpt-5.1
OpenAI: openai/gpt-5.1-2025-11-13
OpenAI: openai/gpt-5.1-chat-latest
OpenAI: openai/gpt-5.1-codex
OpenAI: openai/gpt-5.1-codex-mini
OpenAI: openai/gpt-5.1-codex-max
OpenAI: openai/gpt-5.2
OpenAI: openai/gpt-5.2-2025-12-11
OpenAI: openai/gpt-5.2-chat-latest
OpenAI: openai/gpt-5.2-codex
OpenAI: openai/gpt-5.2-pro
OpenAI: openai/gpt-5.2-pro-2025-12-11
OpenAI: openai/gpt-5.3-chat-latest
OpenAI: openai/gpt-5.3-codex
OpenAI: openai/gpt-5.4
OpenAI: openai/gpt-5.4-2026-03-05
OpenAI: openai/gpt-5.4-pro
OpenAI: openai/gpt-5.4-pro-2026-03-05
```
<!-- [[[end]]] -->
Add `--options` to see a full list of options that can be provided to each model.

The `o3-streaming` model ID exists because o3 currently requires a verified organization in order to support streaming. If you have a verified organization you can use `o3-streaming` - everyone else should use `o3`.

## Web Search

Enable OpenAI's hosted `web_search` tool like this:

```bash
llm -m openai/gpt-5.4 \
  -o openai_tools web_search \
  "Top 3 OpenAI stories from this week"
```

Optional search controls:

- `-o web_search_domains openai.com,wikipedia.org`
- `-o web_search_live false`
- `-o web_search_context_size high`
- `-o web_search_sources true`

## Development

To set up this plugin locally, first checkout the code. Then create a new virtual environment:
```bash
cd llm-openai-plugin
python -m venv venv
source venv/bin/activate
```
Now install the dependencies and test dependencies:
```bash
llm install -e '.[test]'
```
To run the tests:
```bash
python -m pytest
```

This project uses [pytest-recording](https://github.com/kiwicom/pytest-recording) to record OpenAI API responses for the tests, and [syrupy](https://github.com/syrupy-project/syrupy) to capture snapshots of their results.

If you add a new test that calls the API you can capture the API response and snapshot like this:
```bash
PYTEST_OPENAI_API_KEY="$(llm keys get openai)" pytest --record-mode once --snapshot-update
```
Then review the new snapshots in `tests/__snapshots__/` to make sure they look correct.
