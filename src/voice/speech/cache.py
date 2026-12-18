"""Render cache and request log. A render is stored under a key made of everything that can change the audio, so a repeat costs no request.
The key never contains a secret: it hashes text, system, voice, model and settings only."""
import hashlib
import json
import time
from pathlib import Path


def key(system: str, text: str, voice: str, model: str, settings: dict, repeat: int = 1) -> str:
    blob = json.dumps({"system": system, "text": text, "voice": voice, "model": model, "settings": settings, "repeat": repeat}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class Cache:
    def __init__(self, root: Path):
        self.dir = Path(root) / "cache"; self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(root) / "request_log.jsonl"
        self.requests = 0                 # real (non-cached) renders in this process

    def get(self, k: str):
        p = self.dir / f"{k}.wav"
        return p.read_bytes() if p.exists() else None

    def put(self, k: str, audio: bytes) -> None:
        (self.dir / f"{k}.wav").write_bytes(audio)

    def log(self, **row) -> None:
        row["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        assert not any(k in row for k in ("key", "api_key", "authorization")), "never log a credential"
        with open(self.log_path, "a") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def log_rows(self) -> list[dict]:
        if not self.log_path.exists(): return []
        return [json.loads(l) for l in self.log_path.read_text().splitlines() if l.strip()]
