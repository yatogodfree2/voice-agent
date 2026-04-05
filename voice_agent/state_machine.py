import asyncio
import logging
from enum import Enum, auto

from voice_agent.config import Config
from voice_agent.hotkey import HotkeyListener
from voice_agent.recorder import AudioRecorder
from voice_agent.transcriber import Transcriber
from voice_agent.claude_client import ClaudeClient
from voice_agent.tts import TTSEngine, SentenceBuffer

logger = logging.getLogger(__name__)


class State(Enum):
    IDLE = auto()
    RECORDING = auto()
    TRANSCRIBING = auto()
    PROCESSING = auto()
    CONFIRMING = auto()
    SPEAKING = auto()


class VoiceAgent:
    def __init__(self, config: Config):
        self._config = config
        self._state = State.IDLE
        self._loop: asyncio.AbstractEventLoop | None = None

        self._recorder = AudioRecorder(
            sample_rate=config.sample_rate,
            device=config.input_device,
        )
        self._transcriber = Transcriber(
            model_size=config.whisper_model,
            device=config.whisper_device,
            compute_type=config.whisper_compute_type,
            language=config.language,
            vad_threshold=config.vad_threshold,
        )
        self._claude = ClaudeClient(
            cli_path=config.claude_cli_path,
            flags=config.claude_flags,
        )
        self._tts = TTSEngine(
            voice=config.tts_voice,
            speed=config.tts_speed,
            playback_sample_rate=config.playback_sample_rate,
            output_device=config.output_device,
        )
        self._hotkey: HotkeyListener | None = None
        self._pipeline_task: asyncio.Task | None = None
        self._cancel_transcription = False

    def _set_state(self, new_state: State):
        old = self._state
        self._state = new_state
        logger.info(f"State: {old.name} -> {new_state.name}")

    async def run(self):
        self._loop = asyncio.get_running_loop()
        self._hotkey = HotkeyListener(
            loop=self._loop,
            key_name=self._config.hotkey_name,
            device_path=self._config.hotkey_device,
        )
        self._hotkey.on_press_callback = self._on_key_press
        self._hotkey.on_release_callback = self._on_key_release
        self._hotkey.start()

        logger.info("Voice agent started. Press F6 to speak, release to send. Ctrl+C to exit.")

        try:
            while True:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
        finally:
            self._hotkey.stop()
            logger.info("Voice agent stopped")

    async def _on_key_press(self):
        try:
            if self._state == State.IDLE:
                self._start_recording()

            elif self._state == State.SPEAKING:
                logger.info("Barge-in: interrupting playback")
                self._tts.cancel()
                await self._claude.cancel()
                if self._pipeline_task and not self._pipeline_task.done():
                    self._pipeline_task.cancel()
                self._tts.reset()
                self._start_recording()

            elif self._state == State.PROCESSING:
                logger.info("Barge-in: cancelling processing")
                await self._claude.cancel()
                if self._pipeline_task and not self._pipeline_task.done():
                    self._pipeline_task.cancel()
                self._tts.reset()
                self._start_recording()

            elif self._state == State.TRANSCRIBING:
                logger.info("Cancel transcription, re-recording")
                self._cancel_transcription = True
                self._start_recording()

            elif self._state == State.CONFIRMING:
                # Long hold = cancel (handled in on_release as re-record)
                logger.info("Barge-in from confirming")
                self._tts.cancel()
                if self._pipeline_task and not self._pipeline_task.done():
                    self._pipeline_task.cancel()
                self._tts.reset()
                self._start_recording()

        except Exception as e:
            logger.error(f"Error in on_key_press: {e}", exc_info=True)
            self._set_state(State.IDLE)

    def _start_recording(self):
        self._set_state(State.RECORDING)
        self._recorder.start_recording()

    async def _on_key_release(self):
        try:
            if self._state != State.RECORDING:
                return

            audio = self._recorder.stop_recording()
            self._set_state(State.TRANSCRIBING)

            # Spawn pipeline as task so event loop stays responsive
            self._pipeline_task = asyncio.create_task(self._run_pipeline(audio))

        except Exception as e:
            logger.error(f"Error in on_key_release: {e}", exc_info=True)
            self._set_state(State.IDLE)

    async def _run_pipeline(self, audio):
        try:
            # Transcribe
            self._cancel_transcription = False
            text = await self._transcriber.transcribe(audio)

            if self._cancel_transcription:
                logger.info("Transcription result discarded (cancelled)")
                return

            if not text:
                self._set_state(State.IDLE)
                return

            # Process with Claude
            self._set_state(State.PROCESSING)
            sentence_buffer = SentenceBuffer()
            sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()

            # Launch TTS as a concurrent task so it speaks while Claude streams
            tts_task = asyncio.create_task(self._tts.speak_streamed(sentence_queue))

            full_response = ""
            async for delta in self._claude.send(text):
                full_response += delta
                sentences = sentence_buffer.feed(delta)
                for sentence in sentences:
                    await sentence_queue.put(sentence)

            # Flush remaining text
            remaining = sentence_buffer.flush()
            if remaining:
                await sentence_queue.put(remaining)
            await sentence_queue.put(None)  # End sentinel

            if not full_response.strip():
                self._set_state(State.IDLE)
                tts_task.cancel()
                return

            # Command confirmation gate
            if self._config.confirm_commands and self._claude.has_tool_use:
                self._set_state(State.CONFIRMING)
                logger.info("Tool use detected, awaiting confirmation")
                # For now, proceed directly — full confirmation UX requires
                # additional hotkey interaction tracking which will be added
                # in a future iteration. The gate is logged for awareness.

            # Wait for TTS to finish
            self._set_state(State.SPEAKING)
            self._tts.reset()
            await tts_task
            self._set_state(State.IDLE)

        except asyncio.CancelledError:
            logger.info("Pipeline cancelled (barge-in)")
            # State is already set by the barge-in handler
        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
            self._set_state(State.IDLE)
