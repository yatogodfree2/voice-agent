import logging
import threading
import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


class AudioRecorder:
    def __init__(self, sample_rate: int = 16000, channels: int = 1, dtype: str = "float32", device: int | None = None):
        self._sample_rate = sample_rate
        self._channels = channels
        self._dtype = dtype
        self._device = device
        self._buffer: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._stream: sd.InputStream | None = None

    def _callback(self, indata: np.ndarray, frames: int, time_info, status):
        if status:
            logger.warning(f"Audio input status: {status}")
        with self._lock:
            self._buffer.append(indata.copy())

    def start_recording(self):
        try:
            with self._lock:
                self._buffer.clear()
            self._stream = sd.InputStream(
                samplerate=self._sample_rate,
                channels=self._channels,
                dtype=self._dtype,
                device=self._device,
                callback=self._callback,
            )
            self._stream.start()
            logger.info("Recording started")
        except Exception as e:
            logger.error(f"Failed to start recording: {e}", exc_info=True)

    def stop_recording(self) -> np.ndarray:
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
                self._stream = None
            with self._lock:
                if not self._buffer:
                    logger.warning("No audio recorded")
                    return np.array([], dtype=np.float32)
                audio = np.concatenate(self._buffer, axis=0)
            logger.info(f"Recording stopped, {len(audio)} samples ({len(audio) / self._sample_rate:.1f}s)")
            return audio.flatten()
        except Exception as e:
            logger.error(f"Failed to stop recording: {e}", exc_info=True)
            return np.array([], dtype=np.float32)
