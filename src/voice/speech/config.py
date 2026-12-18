"""Settings and key handling for the speech comparison.
Keys come from the environment only. Nothing in this module prints, logs or returns a key except `key()` itself, whose value goes straight into a request header."""
import hashlib
import json
import os
from pathlib import Path
import yaml

HERE = Path(__file__).parent
ROOT = HERE.parents[2]


class Cfg:
    """Attribute access over the YAML (cfg.kokoro.voice)."""
    def __init__(self, d): self._d = d
    def __getattr__(self, k):
        v = self._d[k]
        return Cfg(v) if isinstance(v, dict) else v
    def get(self, k, default=None): return self._d.get(k, default)
    def raw(self): return self._d


def load(path=None) -> Cfg:
    return Cfg(yaml.safe_load(open(path or HERE / "config.yaml")))


def work_dir(cfg: Cfg) -> Path:
    base = Path(os.environ.get("RECSYS_WORK") or ROOT / ".local" / "work")
    p = base / cfg.paths.work; p.mkdir(parents=True, exist_ok=True); return p


def repo_path(rel: str) -> Path:
    base = Path("/app") if Path("/app/src").exists() else ROOT
    return base / rel


def key(name: str) -> str:
    aliases = {"GOOGLE_API_KEY": ("GOOGLE_API_KEY", "GEMINI_API_KEY")}      # the docs call it GEMINI_API_KEY; the user's .env uses GOOGLE_API_KEY
    for n in aliases.get(name, (name,)):
        v = os.environ.get(n, "").strip()
        if v: return v
    raise RuntimeError(f"{name} is not set. Put it in .env (git-ignored) or export it; it is read from the environment only.")


def settings_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def guard(plan: dict, cfg: Cfg, yes: bool = False) -> None:
    """plan = {'calls': n} = paid or quota-limited API calls (Gemini). Kokoro runs locally and is not counted.
    Refuses above the limit unless yes (the user's rule: stop and ask)."""
    g = cfg.guard
    if plan["calls"] > g.max_calls and not yes:
        raise SystemExit(f"stopped before any request: {plan['calls']} calls is above {g.max_calls}. Ask the user, then rerun with --yes.")
