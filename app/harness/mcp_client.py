"""MCP client manager: connects to every server in mcp_servers.json at startup and
exposes their tools to the agent as `mcp__<server>__<tool>`."""
from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.config import ROOT, settings

log = logging.getLogger("harness.mcp")


class MCPManager:
    def __init__(self):
        self.stack = AsyncExitStack()
        self.sessions: dict[str, ClientSession] = {}
        self.tools: list[dict] = []   # [{server, name, full_name, description, input_schema, ptc_allowed}]
        self.errors: dict[str, str] = {}

    async def start(self):
        if not settings.enable_mcp or not settings.mcp_config_path.exists():
            return
        cfg = json.loads(settings.mcp_config_path.read_text()).get("servers", {})
        for name, spec in cfg.items():
            try:
                cmd = sys.executable if spec["command"] in {"python", "python3"} else spec["command"]
                env = {**os.environ, "PYTHONPATH": str(ROOT), **spec.get("env", {})}
                params = StdioServerParameters(command=cmd, args=spec.get("args", []), env=env, cwd=str(ROOT))
                read, write = await self.stack.enter_async_context(stdio_client(params))
                sess = await self.stack.enter_async_context(ClientSession(read, write))
                await sess.initialize()
                listed = await sess.list_tools()
                self.sessions[name] = sess
                for t in listed.tools:
                    self.tools.append({
                        "server": name, "name": t.name, "full_name": f"mcp__{name}__{t.name}",
                        "description": f"[MCP:{name}] {t.description or ''}".strip(),
                        "input_schema": t.inputSchema or {"type": "object", "properties": {}},
                        "ptc_allowed": spec.get("ptc_allowed", True),
                    })
                log.info("MCP server %s connected with %d tools", name, len(listed.tools))
            except Exception as e:  # noqa: BLE001
                self.errors[name] = f"{type(e).__name__}: {e}"
                log.warning("MCP server %s failed: %s", name, e)

    async def call(self, server: str, tool: str, args: dict):
        res = await self.sessions[server].call_tool(tool, args)
        texts = [c.text for c in res.content if getattr(c, "type", "") == "text"]
        joined = "\n".join(texts)
        if res.isError:
            raise RuntimeError(joined or "MCP tool error")
        try:
            return json.loads(joined)
        except (json.JSONDecodeError, TypeError):
            return joined

    async def stop(self):
        try:
            await self.stack.aclose()
        except Exception:  # noqa: BLE001
            pass


mcp_manager = MCPManager()
