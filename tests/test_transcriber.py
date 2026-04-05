import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from voice_agent.transcriber import Transcriber


class TestTranscriber:
    @pytest.mark.asyncio
    async def test_empty_audio_returns_empty(self):
        t = Transcriber()
        result = await t.transcribe(np.array([], dtype=np.float32))
        assert result == ""

    @pytest.mark.asyncio
    async def test_transcribe_with_mock_model(self):
        t = Transcriber()

        mock_segment = MagicMock()
        mock_segment.text = " Привет мир "
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([mock_segment], MagicMock())

        t._model = mock_model

        audio = np.random.randn(16000).astype(np.float32)
        result = await t.transcribe(audio)
        assert result == "Привет мир"
        mock_model.transcribe.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_speech_returns_empty(self):
        t = Transcriber()
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([], MagicMock())
        t._model = mock_model

        audio = np.zeros(16000, dtype=np.float32)
        result = await t.transcribe(audio)
        assert result == ""
