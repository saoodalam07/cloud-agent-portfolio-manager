"""Per-session code sandbox.

Two backends share one interface:

* SubprocessSandbox - runs commands as child processes inside a per-session
  workspace folder with CPU / memory / file-size limits, a scrubbed environment
  (no API keys) and hard timeouts. Works on any host (Render, Railway, a VM).
* DockerSandbox     - runs every command in a throw-away container with
  `--network none`, memory/CPU/PID limits and only the workspace mounted.
  Use this on a VM where Docker is available (EC2, GCE, a droplet).

Both backends also implement `run_program()`: the Programmatic Tool Calling
runtime. The agent writes a Python program that calls harness tools
(`tools.get_quote(symbol="AAPL")`). Tool calls travel over a JSON-lines protocol
on stdin/stdout, so it works even with `--network none`.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Awaitable, Callable

from app.config import settings

RS = "\x1e"  # record separator marks protocol lines
MAX_OUT = 20000

PTC_PRELUDE = r'''
import sys as _sys, json as _json, traceback as _tb
_proto_out, _proto_in = _sys.__stdout__, _sys.__stdin__
def _send(m):
    _proto_out.write("\x1e" + _json.dumps(m, default=str) + "\n"); _proto_out.flush()
class _Printer:
    def write(self, s):
        if s: _send({"type": "stdout", "data": s})
        return len(s)
    def flush(self): pass
    def isatty(self): return False
_sys.stdout = _Printer()
class ToolError(Exception): pass
_n = [0]
def call_tool(name, **kwargs):
    """Call a harness tool from inside the program. Returns parsed JSON."""
    _n[0] += 1
    _send({"type": "tool_call", "id": _n[0], "name": name, "args": kwargs})
    line = _proto_in.readline()
    if not line:
        raise ToolError("harness closed the channel")
    resp = _json.loads(line)
    if resp.get("error"):
        raise ToolError(f"{name}: {resp['error']}")
    return resp.get("result")
class _Tools:
    def __getattr__(self, name):
        return lambda **kw: call_tool(name, **kw)
tools = _Tools()
_src = open(__file__.replace("_ptc_main.py", "_ptc_user.py")).read()
try:
    exec(compile(_src, "program.py", "exec"), {"__name__": "__main__", "tools": tools,
         "call_tool": call_tool, "ToolError": ToolError})
    _send({"type": "done"})
except SystemExit:
    _send({"type": "done"})
except BaseException:
    _send({"type": "error", "traceback": _tb.format_exc(limit=8)})
'''

ToolHandler = Callable[[str, dict], Awaitable[object]]


def _clip(s: str, n: int = MAX_OUT) -> str:
    return s if len(s) <= n else s[: n // 2] + f"\n... [{len(s) - n} chars truncated] ...\n" + s[-n // 2:]


class BaseSandbox:
    def __init__(self, session_id: str):
        safe = "".join(ch for ch in session_id if ch.isalnum() or ch in "-_")[:64] or "default"
        self.session_id = safe
        self.root = (settings.data_dir / "workspaces" / safe).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    # ---------- file ops (host side, path-confined) ----------
    def _path(self, rel: str) -> Path:
        p = (self.root / rel.lstrip("/").removeprefix("workspace/")).resolve()
        if p != self.root and self.root not in p.parents:
            raise PermissionError(f"path escapes sandbox: {rel}")
        return p

    def write_file(self, path: str, content: str) -> dict:
        p = self._path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return {"path": str(p.relative_to(self.root)), "bytes": len(content.encode())}

    def read_file(self, path: str, max_chars: int = 12000) -> dict:
        p = self._path(path)
        if not p.is_file():
            raise FileNotFoundError(path)
        txt = p.read_text(errors="replace")
        return {"path": path, "content": _clip(txt, max_chars), "total_chars": len(txt)}

    def list_files(self) -> list[dict]:
        out = []
        for p in sorted(self.root.rglob("*")):
            rel = p.relative_to(self.root)
            if any(part.startswith(".") or part.startswith("_ptc_") or part == "__pycache__" for part in rel.parts):
                continue
            if p.is_file():
                out.append({"path": str(rel), "bytes": p.stat().st_size})
        return out[:500]

    def reset(self):
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)

    # ---------- execution ----------
    def _argv(self, inner: list[str]) -> list[str]:
        raise NotImplementedError

    def _popen_kwargs(self) -> dict:
        return {}

    async def run(self, command: str, timeout: int | None = None) -> dict:
        timeout = timeout or settings.sandbox_timeout_s
        t0 = time.time()
        proc = await asyncio.create_subprocess_exec(
            *self._argv(["bash", "-lc", command]),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            stdin=asyncio.subprocess.DEVNULL, **self._popen_kwargs())
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout)
            code, timed_out = proc.returncode, False
        except asyncio.TimeoutError:
            proc.kill()
            out, err = await proc.communicate()
            code, timed_out = -9, True
        return {"exit_code": code, "timed_out": timed_out, "duration_s": round(time.time() - t0, 2),
                "stdout": _clip(out.decode(errors="replace")), "stderr": _clip(err.decode(errors="replace"))}

    async def run_program(self, code: str, tool_handler: ToolHandler, allowed_tools: set[str],
                          timeout: int | None = None, on_event=None) -> dict:
        """Programmatic Tool Calling: run `code`, servicing tool calls it makes."""
        timeout = timeout or settings.sandbox_timeout_s
        (self.root / "_ptc_user.py").write_text(code)
        (self.root / "_ptc_main.py").write_text(PTC_PRELUDE)
        t0 = time.time()
        proc = await asyncio.create_subprocess_exec(
            *self._argv(["python3", "-u", "_ptc_main.py"]),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, limit=2**22, **self._popen_kwargs())
        printed, calls, error, status = [], [], None, "ok"

        async def pump():
            nonlocal error, status
            assert proc.stdout and proc.stdin
            while True:
                line = await proc.stdout.readline()
                if not line:
                    return
                s = line.decode(errors="replace")
                if not s.startswith(RS):
                    printed.append(s)
                    continue
                msg = json.loads(s[1:])
                t = msg.get("type")
                if t == "stdout":
                    printed.append(msg["data"])
                elif t == "tool_call":
                    name, args = msg["name"], msg.get("args") or {}
                    t1 = time.time()
                    if name not in allowed_tools:
                        resp = {"id": msg["id"], "error": f"tool '{name}' not allowed in programs. Allowed: {sorted(allowed_tools)}"}
                    else:
                        try:
                            resp = {"id": msg["id"], "result": await tool_handler(name, args)}
                        except Exception as e:  # noqa: BLE001
                            resp = {"id": msg["id"], "error": f"{type(e).__name__}: {e}"}
                    calls.append({"name": name, "args": args, "ok": "error" not in resp,
                                  "ms": int((time.time() - t1) * 1000)})
                    if on_event:
                        await on_event({"type": "ptc_tool_call", "name": name, "args": args, "ok": "error" not in resp})
                    proc.stdin.write((json.dumps(resp, default=str) + "\n").encode())
                    await proc.stdin.drain()
                elif t == "error":
                    error, status = msg["traceback"], "error"
                elif t == "done":
                    pass

        try:
            await asyncio.wait_for(pump(), timeout)
            await asyncio.wait_for(proc.wait(), 5)
        except asyncio.TimeoutError:
            proc.kill()
            status, error = "timeout", f"program exceeded {timeout}s"
        stderr = (await proc.stderr.read()).decode(errors="replace") if proc.stderr else ""
        for f in ("_ptc_user.py", "_ptc_main.py"):
            (self.root / f).unlink(missing_ok=True)
        return {"status": status, "output": _clip("".join(printed)), "error": error,
                "stderr": _clip(stderr, 4000), "tool_calls": calls,
                "duration_s": round(time.time() - t0, 2)}


class SubprocessSandbox(BaseSandbox):
    backend = "subprocess"

    def _argv(self, inner):
        if inner[0] == "python3":
            inner = [sys.executable, *inner[1:]]
        return inner

    def _popen_kwargs(self):
        mem = settings.sandbox_memory_mb * 1024 * 1024
        cpu = settings.sandbox_timeout_s + 5

        def limits():  # runs in the child before exec
            import resource
            os.setsid()
            for res, val in ((resource.RLIMIT_CPU, cpu), (resource.RLIMIT_FSIZE, 50 * 1024 * 1024),
                             (resource.RLIMIT_AS, max(mem * 4, 1024 * 1024 * 1024))):
                try:
                    resource.setrlimit(res, (val, val))
                except (ValueError, OSError):
                    pass

        env = {
            "PATH": f"{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(self.root), "LANG": "C.UTF-8", "MPLBACKEND": "Agg",
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
        }  # deliberately no API keys / secrets
        return {"cwd": str(self.root), "env": env, "preexec_fn": limits}


class DockerSandbox(BaseSandbox):
    backend = "docker"

    def _argv(self, inner):
        return ["docker", "run", "--rm", "-i", "--network", "none",
                "--memory", f"{settings.sandbox_memory_mb}m", "--cpus", "1", "--pids-limit", "128",
                "--security-opt", "no-new-privileges", "--cap-drop", "ALL",
                "-v", f"{self.root}:/workspace", "-w", "/workspace",
                "-e", "MPLBACKEND=Agg", settings.sandbox_image, *inner]


_sandboxes: dict[str, BaseSandbox] = {}


def get_sandbox(session_id: str) -> BaseSandbox:
    if session_id not in _sandboxes:
        cls = DockerSandbox if settings.sandbox_backend == "docker" else SubprocessSandbox
        _sandboxes[session_id] = cls(session_id)
    return _sandboxes[session_id]
