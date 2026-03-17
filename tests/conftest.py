import os
import pytest
import sys


os.environ["LLM_LOAD_PLUGINS"] = "llm-openai-plugin"
sys._called_from_test = True


@pytest.fixture(scope="module")
def vcr_config():
    return {"filter_headers": ["Authorization"]}
