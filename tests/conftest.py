import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MARKET_PROVIDER", "synthetic")
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="capm-test-"))
os.environ["ANTHROPIC_API_KEY"] = ""          # force offline LLM in tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
