"""Stand-ins for the two engines, for testing the harness without a key, a download or a bill. NOT results: the 'speech' is a synthetic voiced hum with word-sized bursts and pauses.
FakeGemini speaks the Interactions API shape and counts requests; modes: good, truncated, clipped, no_audio, raw_pcm (audio/l16), rate_limit (first N requests get 429).
fake_kokoro_factory replaces kokoro_tts.PIPELINE_FACTORY."""
import base64
import http.server
import io
import json
import threading

import numpy as np


def synth(text: str, rate: int = 24000, wpm: float = 150.0, mode: str = "good") -> np.ndarray:
    words = text.split(); per = 60.0 / wpm; out = []
    for w in words:
        n = int(rate * per * 0.78); t = np.arange(n) / rate; f0 = 200 + 12 * np.sin(2 * np.pi * 5 * t)
        sig = sum(np.sin(2 * np.pi * np.cumsum(f0) / rate * h) / h for h in (1, 2, 3, 4)) * np.hanning(n) * 0.25
        out.append(sig); out.append(np.zeros(int(rate * per * 0.22)))
        if w.endswith((".", "?", "!")): out.append(np.zeros(int(rate * 0.45)))
    x = np.concatenate(out).astype("float32")
    if mode == "truncated": x = x[: int(len(x) * 0.4)]
    if mode == "clipped": x = np.clip(x * 8, -1, 1)
    return x


def wav_bytes(x: np.ndarray, rate: int = 24000) -> bytes:
    import soundfile as sf
    b = io.BytesIO(); sf.write(b, x, rate, format="WAV", subtype="PCM_16"); return b.getvalue()


class FakeGemini:
    def __init__(self, mode="good", port=0, rate_limit_first=0, daily_limit=None):
        self.mode, self.requests, self.headers, self.limit, self.daily = mode, [], [], rate_limit_first, daily_limit
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"]))); outer.requests.append(body); outer.headers.append(dict(self.headers))
                if len(outer.requests) <= outer.limit: return self._send(429, {"error": {"message": "quota"}})
                if outer.daily is not None and len(outer.requests) > outer.daily: return self._send(429, {"error": {"message": f"Rate limit exceeded (limit: {outer.daily} requests per day on Free Tier)"}})
                text = body["input"][0]["content"][0]["text"]
                if outer.mode == "no_audio": return self._send(200, {"steps": [{"type": "model_output", "content": [{"type": "text", "text": "I cannot do that"}]}]})
                x = synth(text, mode="truncated" if outer.mode == "truncated" else "clipped" if outer.mode == "clipped" else "good")
                if outer.mode == "raw_pcm": data = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
                else: data = wav_bytes(x)
                self._send(200, {"steps": [{"type": "model_output", "content": [{"type": "audio", "data": base64.b64encode(data).decode()}]}]})

            def _send(self, code, obj):
                b = json.dumps(obj).encode(); self.send_response(code); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)

            def log_message(self, *a): pass
        self.srv = http.server.HTTPServer(("127.0.0.1", port), H); self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    @property
    def url(self): return f"http://127.0.0.1:{self.port}"
    def close(self): self.srv.shutdown()


def fake_kokoro_factory(mode="good"):
    def factory(cfg):
        def pipe(text, voice=None, speed=1, split_pattern=None):
            yield "", "", synth(text, 24000, 150.0 * speed, mode)
        return pipe
    return factory
