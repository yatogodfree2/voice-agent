import asyncio
import logging
import re
import numpy as np
import sounddevice as sd
import edge_tts
from voice_agent.audio_utils import decode_mp3_to_pcm

logger = logging.getLogger(__name__)

# Patterns to protect from sentence splitting
_URL_PATTERN = re.compile(r'https?://\S+')
_ABBREV_PATTERN = re.compile(r'\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|e\.g|i\.e)\.')
_ELLIPSIS_PATTERN = re.compile(r'\.\.\.')

# Sentence boundary: punctuation followed by space and capital letter (Latin or Cyrillic)
_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-ZА-ЯЁ])')

_PLACEHOLDER_BASE = "\x00PROTECT"


class SentenceBuffer:
    def __init__(self):
        self._buffer = ""

    def feed(self, text_delta: str) -> list[str]:
        self._buffer += text_delta

        # Protect patterns from splitting
        protected = self._buffer
        placeholders = []

        for pattern in [_URL_PATTERN, _ELLIPSIS_PATTERN, _ABBREV_PATTERN]:
            matches = list(pattern.finditer(protected))
            for match in reversed(matches):  # Reverse to preserve offsets
                placeholder = f"{_PLACEHOLDER_BASE}{len(placeholders)}\x00"
                placeholders.append((placeholder, match.group()))
                protected = protected[:match.start()] + placeholder + protected[match.end():]

        # Split on sentence boundaries
        parts = _SENTENCE_SPLIT.split(protected)

        if len(parts) <= 1:
            # No split found — check fallback (flush after 200 chars)
            if len(self._buffer) > 200:
                result = self._buffer
                self._buffer = ""
                return [result]
            return []

        # All parts except the last are complete sentences
        sentences = []
        for part in parts[:-1]:
            # Restore placeholders
            for placeholder, original in placeholders:
                part = part.replace(placeholder, original)
            sentences.append(part.strip())

        # Last part goes back to buffer
        remainder = parts[-1]
        for placeholder, original in placeholders:
            remainder = remainder.replace(placeholder, original)
        self._buffer = remainder

        return [s for s in sentences if s]

    def flush(self) -> str | None:
        if self._buffer.strip():
            result = self._buffer.strip()
            self._buffer = ""
            return result
        self._buffer = ""
        return None


class TTSEngine:
    def __init__(self, voice: str = "ru-RU-SvetlanaNeural", speed: str = "+10%",
                 playback_sample_rate: int = 24000, output_device: int | None = None):
        self._voice = voice
        self._speed = speed
        self._sample_rate = playback_sample_rate
        self._device = output_device
        self._cancel_event = asyncio.Event()
        self._stream: sd.OutputStream | None = None

    async def speak_streamed(self, sentence_queue: asyncio.Queue[str | None]):
        self._cancel_event.clear()
        try:
            self._stream = sd.OutputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
                device=self._device,
            )
            self._stream.start()
        except Exception as e:
            logger.error(f"Failed to open audio output stream: {e}", exc_info=True)
            return
        logger.info("TTS playback started")

        try:
            while True:
                if self._cancel_event.is_set():
                    logger.info("TTS cancelled")
                    break

                try:
                    sentence = await asyncio.wait_for(sentence_queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    continue

                if sentence is None:  # End sentinel
                    break

                logger.debug(f"Speaking: {sentence[:50]}...")
                await self._speak_sentence(sentence)

                if self._cancel_event.is_set():
                    break
        except Exception as e:
            logger.error(f"TTS playback error: {e}", exc_info=True)
        finally:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
                self._stream = None
            logger.info("TTS playback stopped")

    async def _speak_sentence(self, text: str):
        communicate = edge_tts.Communicate(text, voice=self._voice, rate=self._speed)
        audio_chunks: list[bytes] = []

        try:
            async for chunk in communicate.stream():
                if self._cancel_event.is_set():
                    return
                if chunk["type"] == "audio":
                    audio_chunks.append(chunk["data"])
        except asyncio.TimeoutError:
            logger.error("TTS stream timed out")
            return
        except Exception as e:
            logger.error(f"TTS stream error: {e}")
            return

        if not audio_chunks:
            return

        mp3_data = b"".join(audio_chunks)
        pcm = await decode_mp3_to_pcm(mp3_data, self._sample_rate)

        if len(pcm) == 0 or self._cancel_event.is_set():
            return

        # Write PCM to output stream in chunks
        chunk_size = self._sample_rate // 10  # 100ms chunks
        loop = asyncio.get_running_loop()
        for i in range(0, len(pcm), chunk_size):
            if self._cancel_event.is_set():
                return
            chunk = pcm[i:i + chunk_size]
            await loop.run_in_executor(None, self._stream.write, chunk.reshape(-1, 1))

    def cancel(self):
        self._cancel_event.set()
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
        logger.info("TTS cancel requested")

    def reset(self):
        self._cancel_event.clear()
