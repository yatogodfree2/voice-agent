from dataclasses import dataclass, field
import os


@dataclass
class Config:
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    language: str = "ru"
    tts_voice: str = "ru-RU-SvetlanaNeural"
    tts_speed: str = "+10%"
    sample_rate: int = 16000
    playback_sample_rate: int = 24000
    hotkey_name: str = "KEY_F6"
    claude_cli_path: str = "/home/yatogodfree/.local/bin/claude"
    claude_flags: list[str] = field(default_factory=lambda: [
        "-p", "--output-format", "stream-json",
        "--verbose", "--dangerously-skip-permissions",
    ])
    vad_threshold: float = 0.5
    input_device: int | None = None
    output_device: int | None = None
    hotkey_device: str | None = None
    confirm_commands: bool = True

    @classmethod
    def from_env(cls) -> "Config":
        kwargs = {}
        prefix = "VOICE_AGENT_"
        for f in cls.__dataclass_fields__:
            env_key = prefix + f.upper()
            val = os.environ.get(env_key)
            if val is not None:
                field_type = cls.__dataclass_fields__[f].type
                if field_type == "int":
                    val = int(val)
                elif field_type == "float":
                    val = float(val)
                elif field_type == "bool":
                    val = val.lower() in ("1", "true", "yes")
                elif field_type == "int | None":
                    val = int(val) if val else None
                kwargs[f] = val
        return cls(**kwargs)
