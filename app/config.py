"""Central configuration. Everything is read from environment variables so the
same image runs locally, in Docker, and on any cloud host."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # LLM
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    model: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"))
    max_output_tokens: int = int(os.getenv("MAX_OUTPUT_TOKENS", "4096"))
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "25"))

    # Context management
    context_budget_tokens: int = int(os.getenv("CONTEXT_BUDGET_TOKENS", "60000"))
    compact_at_ratio: float = float(os.getenv("COMPACT_AT_RATIO", "0.7"))
    keep_recent_tool_results: int = int(os.getenv("KEEP_RECENT_TOOL_RESULTS", "4"))
    keep_recent_messages: int = int(os.getenv("KEEP_RECENT_MESSAGES", "8"))
    max_tool_result_chars: int = int(os.getenv("MAX_TOOL_RESULT_CHARS", "6000"))

    # Sandbox
    sandbox_backend: str = field(default_factory=lambda: os.getenv("SANDBOX_BACKEND", "subprocess"))  # subprocess | docker
    sandbox_image: str = os.getenv("SANDBOX_IMAGE", "cloud-harness-sandbox:latest")
    sandbox_timeout_s: int = int(os.getenv("SANDBOX_TIMEOUT_S", "60"))
    sandbox_memory_mb: int = int(os.getenv("SANDBOX_MEMORY_MB", "512"))

    # Market data
    market_provider: str = field(default_factory=lambda: os.getenv("MARKET_PROVIDER", "nasdaq"))  # nasdaq (-> yahoo -> synthetic) | yahoo | synthetic
    benchmark: str = os.getenv("BENCHMARK_SYMBOL", "QQQ")
    risk_free_rate: float = float(os.getenv("RISK_FREE_RATE", "0.04"))
    quote_cache_s: int = int(os.getenv("QUOTE_CACHE_S", "30"))

    # Jira
    jira_base_url: str = os.getenv("JIRA_BASE_URL", "")          # https://yourteam.atlassian.net
    jira_email: str = os.getenv("JIRA_EMAIL", "")
    jira_api_token: str = os.getenv("JIRA_API_TOKEN", "")
    jira_project_key: str = os.getenv("JIRA_PROJECT_KEY", "SCRUM")
    jira_log_runs: bool = _bool("JIRA_LOG_RUNS", False)

    # MCP
    mcp_config_path: Path = Path(os.getenv("MCP_CONFIG", str(ROOT / "mcp_servers.json")))
    enable_mcp: bool = _bool("ENABLE_MCP", True)

    # Storage / auth
    data_dir: Path = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
    app_token: str = os.getenv("APP_TOKEN", "")  # if set, API requires "Authorization: Bearer <token>"

    @property
    def offline_llm(self) -> bool:
        return not self.anthropic_api_key

    @property
    def jira_enabled(self) -> bool:
        return bool(self.jira_base_url and self.jira_email and self.jira_api_token)


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
