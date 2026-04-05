import json
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from pathlib import Path
from voice_agent.claude_client import ClaudeClient, SESSION_FILE


def _make_mock_stdout(lines: list[str]):
    """Create an async iterable that yields encoded lines, mimicking process.stdout."""
    async def _aiter():
        for line in lines:
            yield (line + "\n").encode()
    return _aiter()


class TestDeltaComputation:
    """Test that cumulative text is correctly converted to deltas."""

    @pytest.mark.asyncio
    async def test_delta_from_cumulative(self):
        lines = [
            json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Hello"}]}}),
            json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Hello world"}]}}),
            json.dumps({"type": "result", "session_id": "sid-1"}),
        ]

        with patch.object(ClaudeClient, "_load_session_id", return_value=None):
            client = ClaudeClient("/usr/bin/echo", ["-p"])

        mock_proc = AsyncMock()
        mock_proc.stdout = _make_mock_stdout(lines)
        mock_proc.wait = AsyncMock(return_value=0)
        mock_proc.pid = 12345
        mock_proc.returncode = None

        with patch("asyncio.create_subprocess_exec", return_value=mock_proc), \
             patch("os.getpgid", return_value=12345), \
             patch.object(client, "_save_session_id"):
            deltas = []
            async for delta in client.send("test"):
                deltas.append(delta)

        assert deltas == ["Hello", " world"]

    @pytest.mark.asyncio
    async def test_session_id_extraction(self):
        lines = [
            json.dumps({"type": "result", "session_id": "my-session"}),
        ]

        with patch.object(ClaudeClient, "_load_session_id", return_value=None):
            client = ClaudeClient("/usr/bin/echo", ["-p"])

        mock_proc = AsyncMock()
        mock_proc.stdout = _make_mock_stdout(lines)
        mock_proc.wait = AsyncMock(return_value=0)
        mock_proc.pid = 12345
        mock_proc.returncode = None

        with patch("asyncio.create_subprocess_exec", return_value=mock_proc), \
             patch("os.getpgid", return_value=12345), \
             patch.object(client, "_save_session_id") as mock_save:
            async for _ in client.send("test"):
                pass
            mock_save.assert_called_once_with("my-session")

    @pytest.mark.asyncio
    async def test_tool_use_detection(self):
        lines = [
            json.dumps({"type": "assistant", "message": {"content": [
                {"type": "text", "text": "Running..."},
                {"type": "tool_use", "id": "t1", "name": "bash"},
            ]}}),
            json.dumps({"type": "result", "session_id": "sid-2"}),
        ]

        with patch.object(ClaudeClient, "_load_session_id", return_value=None):
            client = ClaudeClient("/usr/bin/echo", ["-p"])

        mock_proc = AsyncMock()
        mock_proc.stdout = _make_mock_stdout(lines)
        mock_proc.wait = AsyncMock(return_value=0)
        mock_proc.pid = 12345
        mock_proc.returncode = None

        with patch("asyncio.create_subprocess_exec", return_value=mock_proc), \
             patch("os.getpgid", return_value=12345), \
             patch.object(client, "_save_session_id"):
            async for _ in client.send("test"):
                pass
            assert client.has_tool_use is True
