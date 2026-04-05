import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from voice_agent.config import Config
from voice_agent.state_machine import VoiceAgent, State


@pytest.fixture
def agent():
    config = Config()
    with patch("voice_agent.state_machine.HotkeyListener"), \
         patch("voice_agent.state_machine.AudioRecorder") as mock_rec, \
         patch("voice_agent.state_machine.Transcriber") as mock_trans, \
         patch("voice_agent.state_machine.ClaudeClient") as mock_claude, \
         patch("voice_agent.state_machine.TTSEngine") as mock_tts:

        a = VoiceAgent(config)
        a._recorder = mock_rec.return_value
        a._transcriber = mock_trans.return_value
        a._claude = mock_claude.return_value
        a._tts = mock_tts.return_value
        a._loop = asyncio.get_event_loop()
        yield a


class TestStateTransitions:
    @pytest.mark.asyncio
    async def test_idle_to_recording_on_press(self, agent):
        agent._state = State.IDLE
        await agent._on_key_press()
        assert agent._state == State.RECORDING
        agent._recorder.start_recording.assert_called_once()

    @pytest.mark.asyncio
    async def test_recording_to_transcribing_on_release(self, agent):
        agent._state = State.RECORDING
        agent._recorder.stop_recording.return_value = MagicMock()
        await agent._on_key_release()
        assert agent._state == State.TRANSCRIBING

    @pytest.mark.asyncio
    async def test_barge_in_from_speaking(self, agent):
        agent._state = State.SPEAKING
        agent._tts.cancel = MagicMock()
        agent._tts.reset = MagicMock()
        agent._claude.cancel = AsyncMock()
        agent._pipeline_task = None
        await agent._on_key_press()
        assert agent._state == State.RECORDING
        agent._tts.cancel.assert_called_once()

    @pytest.mark.asyncio
    async def test_barge_in_from_processing(self, agent):
        agent._state = State.PROCESSING
        agent._tts.reset = MagicMock()
        agent._claude.cancel = AsyncMock()
        agent._pipeline_task = None
        await agent._on_key_press()
        assert agent._state == State.RECORDING

    @pytest.mark.asyncio
    async def test_cancel_during_transcription(self, agent):
        agent._state = State.TRANSCRIBING
        agent._cancel_transcription = False
        await agent._on_key_press()
        assert agent._state == State.RECORDING
        assert agent._cancel_transcription is True

    @pytest.mark.asyncio
    async def test_ignore_release_when_not_recording(self, agent):
        agent._state = State.IDLE
        await agent._on_key_release()
        assert agent._state == State.IDLE
        agent._recorder.stop_recording.assert_not_called()
