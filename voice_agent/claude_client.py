import asyncio
import atexit
import json
import logging
import os
import signal
from collections.abc import AsyncIterator
from pathlib import Path

logger = logging.getLogger(__name__)

SESSION_FILE = Path.home() / ".voice_agent_session"
_active_pgids: set[int] = set()


def _cleanup_processes():
    for pgid in list(_active_pgids):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        _active_pgids.discard(pgid)

atexit.register(_cleanup_processes)


class ClaudeClient:
    def __init__(self, cli_path: str, flags: list[str]):
        self._cli_path = cli_path
        self._flags = flags
        self._session_id: str | None = self._load_session_id()
        self._process: asyncio.subprocess.Process | None = None
        self._has_tool_use: bool = False

    def _load_session_id(self) -> str | None:
        try:
            return SESSION_FILE.read_text().strip() or None
        except FileNotFoundError:
            return None

    def _save_session_id(self, sid: str):
        self._session_id = sid
        SESSION_FILE.write_text(sid)
        logger.debug(f"Session ID saved: {sid}")

    @property
    def has_tool_use(self) -> bool:
        return self._has_tool_use

    async def send(self, prompt: str) -> AsyncIterator[str]:
        self._has_tool_use = False
        cmd = [self._cli_path] + self._flags
        if self._session_id:
            cmd.extend(["--resume", self._session_id])
        cmd.append(prompt)

        logger.debug(f"Running: {' '.join(cmd[:5])}...")
        try:
            self._process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception as e:
            logger.error(f"Failed to launch Claude CLI: {e}", exc_info=True)
            raise

        try:
            pgid = os.getpgid(self._process.pid)
            _active_pgids.add(pgid)
        except ProcessLookupError:
            pass

        prev_text_len = 0

        try:
            async for line in self._process.stdout:
                line = line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug(f"Non-JSON line: {line}")
                    continue

                msg_type = obj.get("type")

                if msg_type == "assistant":
                    content = obj.get("message", {}).get("content", [])
                    full_text = ""
                    for item in content:
                        if item.get("type") == "text":
                            full_text += item.get("text", "")
                        elif item.get("type") == "tool_use":
                            self._has_tool_use = True

                    if len(full_text) > prev_text_len:
                        delta = full_text[prev_text_len:]
                        prev_text_len = len(full_text)
                        yield delta

                elif msg_type == "result":
                    sid = obj.get("session_id")
                    if sid:
                        self._save_session_id(sid)
        except Exception as e:
            logger.error(f"Error reading Claude CLI output: {e}", exc_info=True)

        local_pgid = None
        try:
            local_pgid = os.getpgid(self._process.pid)
        except ProcessLookupError:
            pass

        await self._process.wait()

        if local_pgid is not None:
            _active_pgids.discard(local_pgid)
        self._process = None

    async def cancel(self):
        proc = self._process
        if proc is None or proc.returncode is not None:
            return

        logger.info("Cancelling Claude CLI subprocess...")
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)

            # Grace period then SIGKILL
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            _active_pgids.discard(pgid)
        except ProcessLookupError:
            pass

        self._process = None

    def clear_session(self):
        self._session_id = None
        try:
            SESSION_FILE.unlink()
        except FileNotFoundError:
            pass
        logger.info("Session cleared")
