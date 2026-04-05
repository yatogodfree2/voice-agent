import pytest
from voice_agent.config import Config


@pytest.fixture
def config():
    return Config()


@pytest.fixture
def mock_claude_stream_output():
    """Sample stream-json lines from Claude CLI."""
    return [
        '{"type":"assistant","message":{"content":[{"type":"text","text":"Привет"}]}}',
        '{"type":"assistant","message":{"content":[{"type":"text","text":"Привет! Как дела?"}]}}',
        '{"type":"result","session_id":"test-session-123"}',
    ]


@pytest.fixture
def mock_claude_tool_use_output():
    """Stream-json with tool_use."""
    return [
        '{"type":"assistant","message":{"content":[{"type":"text","text":"Создаю файл..."},{"type":"tool_use","id":"t1","name":"write_file"}]}}',
        '{"type":"result","session_id":"test-session-456"}',
    ]
