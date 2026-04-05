import asyncio
import logging
import numpy as np

logger = logging.getLogger(__name__)


async def decode_mp3_to_pcm(mp3_data: bytes, sample_rate: int = 24000) -> np.ndarray:
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-i", "pipe:0",
            "-f", "s16le", "-ar", str(sample_rate), "-ac", "1",
            "-loglevel", "error",
            "pipe:1",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except Exception as e:
        logger.error(f"Failed to launch ffmpeg: {e}", exc_info=True)
        return np.array([], dtype=np.float32)

    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(input=mp3_data),
            timeout=10,
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        logger.error("ffmpeg decode timed out")
        return np.array([], dtype=np.float32)

    if proc.returncode != 0:
        logger.error(f"ffmpeg error: {stderr.decode(errors='replace')}")
        return np.array([], dtype=np.float32)

    if not stdout:
        return np.array([], dtype=np.float32)

    pcm_int16 = np.frombuffer(stdout, dtype=np.int16)
    pcm_float32 = pcm_int16.astype(np.float32) / 32768.0
    return pcm_float32
