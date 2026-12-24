"""Shared fixtures for skill unit tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.fixture
def mock_config():
    """A Configuration mock with minimal required fields."""
    config = MagicMock()
    config.llm_model_id = "test-model"
    config.llm_api_key = "test-key"
    config.llm_base_url = "http://test/api"
    config.llm_temperature = 0.0
    config.llm_max_tokens = 1024
    return config


@pytest.fixture
def mock_qa_system():
    """A QASystem mock that returns a valid answer dict."""
    qa = AsyncMock()
    qa.answer.return_value = {
        "reply": "基于教材，库仑定律描述了...",
        "rounds": 2,
        "tool_calls": [{"tool": "rag_search", "query": "库仑定律"}],
        "route": "reasoning",
    }
    return qa


@pytest.fixture
def mock_qa_system_error():
    """A QASystem mock that raises an exception."""
    qa = AsyncMock()
    qa.answer.side_effect = RuntimeError("QA pipeline crashed")
    return qa
