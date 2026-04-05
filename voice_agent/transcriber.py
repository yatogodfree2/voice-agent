import asyncio
import logging
import numpy as np

logger = logging.getLogger(__name__)


class Transcriber:
    def __init__(self, model_size: str = "base", device: str = "cpu",
                 compute_type: str = "int8", language: str = "ru",
                 vad_threshold: float = 0.5):
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._vad_threshold = vad_threshold
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            logger.info(f"Loading Whisper model '{self._model_size}' (device={self._device}, compute_type={self._compute_type})...")
            from faster_whisper import WhisperModel
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )
            logger.info("Whisper model loaded")

    def _transcribe_sync(self, audio: np.ndarray) -> str:
        try:
            self._ensure_model()
            segments, info = self._model.transcribe(
                audio,
                language=self._language,
                vad_filter=True,
                vad_parameters=dict(threshold=self._vad_threshold),
            )
            text = " ".join(seg.text.strip() for seg in segments)
            return text.strip()
        except Exception as e:
            logger.error(f"Transcription failed: {e}", exc_info=True)
            return ""

    async def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) == 0:
            return ""
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(None, self._transcribe_sync, audio)
        if text:
            logger.info(f"Transcribed: {text}")
        else:
            logger.info("No speech detected")
        return text
