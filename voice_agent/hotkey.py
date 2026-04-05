import asyncio
import logging
import threading
import time
from collections.abc import Awaitable, Callable

import evdev

logger = logging.getLogger(__name__)


def _has_alphabet_keys(device: evdev.InputDevice) -> bool:
    """Check if device has alphabet keys (real keyboard, not mouse/gamepad)."""
    caps = device.capabilities().get(evdev.ecodes.EV_KEY, [])
    alphabet_keys = {evdev.ecodes.KEY_A, evdev.ecodes.KEY_Z, evdev.ecodes.KEY_SPACE}
    return alphabet_keys.issubset(set(caps))


def find_keyboard_device() -> evdev.InputDevice:
    """Find the first keyboard-like input device."""
    try:
        devices = [evdev.InputDevice(path) for path in evdev.list_devices()]
    except PermissionError:
        raise RuntimeError(
            "Cannot access input devices. Add user to 'input' group: "
            "sudo usermod -aG input $USER (then log out/in)"
        )

    found = None
    for device in devices:
        if _has_alphabet_keys(device):
            if found is None:
                found = device
            else:
                device.close()
        else:
            device.close()

    if found is None:
        raise RuntimeError(
            "No keyboard device found. Use --hotkey-device /dev/input/eventN "
            "to specify the device manually. Run --check-permissions to list devices."
        )

    logger.info(f"Keyboard device found: {found.name} ({found.path})")
    return found


class HotkeyListener:
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        key_name: str = "KEY_F6",
        device_path: str | None = None,
    ) -> None:
        if device_path:
            self._device = evdev.InputDevice(device_path)
        else:
            self._device = find_keyboard_device()

        # Permission pre-check
        try:
            self._device.read_one()
        except PermissionError:
            raise RuntimeError(
                "Cannot access input devices. Add user to 'input' group: "
                "sudo usermod -aG input $USER (then log out/in)"
            )

        self._loop = loop
        self._key_code: int = evdev.ecodes.ecodes[key_name]
        self.on_press_callback: Callable[[], Awaitable] | None = None
        self.on_release_callback: Callable[[], Awaitable] | None = None
        self._thread: threading.Thread | None = None
        self._running = False

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._listen, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        try:
            self._device.close()
        except Exception:
            pass

    def _listen(self) -> None:
        while self._running:
            try:
                for event in self._device.read_loop():
                    if not self._running:
                        break
                    if event.type != evdev.ecodes.EV_KEY:
                        continue
                    key_event = evdev.categorize(event)
                    if key_event.scancode != self._key_code:
                        continue
                    if key_event.keystate == 1 and self.on_press_callback:
                        logger.debug("Hotkey pressed")
                        self._loop.call_soon_threadsafe(
                            asyncio.ensure_future, self.on_press_callback()
                        )
                    elif key_event.keystate == 0 and self.on_release_callback:
                        logger.debug("Hotkey released")
                        self._loop.call_soon_threadsafe(
                            asyncio.ensure_future, self.on_release_callback()
                        )
            except OSError:
                logger.warning(
                    "Input device disconnected, attempting to reconnect..."
                )
                reconnected = False
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    time.sleep(2)
                    try:
                        self._device = find_keyboard_device()
                        logger.info("Input device reconnected")
                        reconnected = True
                        break
                    except RuntimeError:
                        continue
                if not reconnected:
                    logger.error("Could not reconnect input device")
                    self._running = False
            except Exception as e:
                logger.error(f"Unexpected error in hotkey listener: {e}", exc_info=True)
                time.sleep(1)
