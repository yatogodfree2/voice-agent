import argparse
import asyncio
import logging
import sys

import sounddevice as sd

from voice_agent.config import Config
from voice_agent.state_machine import VoiceAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Voice Agent — голосовой ассистент с Claude Code",
    )
    parser.add_argument("--model", default="base",
                        help="Whisper model size: tiny/base/small/medium/large-v3 (default: base)")
    parser.add_argument("--voice", default="ru-RU-SvetlanaNeural",
                        help="Edge TTS voice (default: ru-RU-SvetlanaNeural)")
    parser.add_argument("--language", default="ru",
                        help="Speech recognition language (default: ru)")
    parser.add_argument("--input-device", type=int, default=None,
                        help="Sounddevice input device index")
    parser.add_argument("--output-device", type=int, default=None,
                        help="Sounddevice output device index")
    parser.add_argument("--hotkey-device", default=None,
                        help="Explicit evdev device path (e.g. /dev/input/event3)")
    parser.add_argument("--new-session", action="store_true",
                        help="Clear persisted Claude session and start fresh")
    parser.add_argument("--no-confirm-commands", action="store_true",
                        help="Disable confirmation gate for tool_use commands")
    parser.add_argument("--list-devices", action="store_true",
                        help="List available audio devices and exit")
    parser.add_argument("--check-permissions", action="store_true",
                        help="Check evdev permissions and exit")
    parser.add_argument("--debug", action="store_true",
                        help="Enable debug logging")
    return parser.parse_args()


def list_devices():
    print("Available audio devices:")
    print(sd.query_devices())


def check_permissions():
    try:
        import evdev
        devices = [evdev.InputDevice(path) for path in evdev.list_devices()]
        if not devices:
            print("ERROR: No input devices found.")
            print("Add your user to the 'input' group:")
            print("  sudo usermod -aG input $USER")
            print("Then log out and back in.")
            sys.exit(1)
        print(f"Found {len(devices)} input devices:")
        for dev in devices:
            print(f"  {dev.path}: {dev.name}")
        print("\nPermissions OK!")
    except PermissionError:
        print("ERROR: Cannot access input devices.")
        print("Add your user to the 'input' group:")
        print("  sudo usermod -aG input $USER")
        print("Then log out and back in.")
        sys.exit(1)


def main():
    args = parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    if args.list_devices:
        list_devices()
        return

    if args.check_permissions:
        check_permissions()
        return

    config = Config(
        whisper_model=args.model,
        language=args.language,
        tts_voice=args.voice,
        input_device=args.input_device,
        output_device=args.output_device,
        hotkey_device=args.hotkey_device,
        confirm_commands=not args.no_confirm_commands,
    )

    if args.new_session:
        from voice_agent.claude_client import ClaudeClient
        client = ClaudeClient(config.claude_cli_path, config.claude_flags)
        client.clear_session()
        print("Session cleared.")

    print("=" * 50)
    print("  Voice Agent v0.1.0")
    print("=" * 50)
    print(f"  Model:    {config.whisper_model} ({config.whisper_device})")
    print(f"  Language: {config.language}")
    print(f"  Voice:    {config.tts_voice}")
    print(f"  Hotkey:   {config.hotkey_name}")
    print("=" * 50)
    print("  Press F6 to speak, release to send.")
    print("  Press F6 while speaking to interrupt.")
    print("  Ctrl+C to exit.")
    print("=" * 50)

    agent = VoiceAgent(config)
    try:
        asyncio.run(agent.run())
    except KeyboardInterrupt:
        print("\nGoodbye!")


if __name__ == "__main__":
    main()
