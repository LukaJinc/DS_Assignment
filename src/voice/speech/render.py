"""Render every (item, system) once through the cache, then build the full-band and phone files.
Systems: kokoro_plain, kokoro_tuned (local, no calls), gemini_r1..rN (N repeats, one real call each). Only Gemini counts against the call guard."""
import time
from pathlib import Path

from src.voice.speech import audio as au
from src.voice.speech import cache as K
from src.voice.speech import config as C
from src.voice.speech import gemini, kokoro_tts


def systems(cfg) -> list[dict]:
    s = [{"system": "kokoro_plain", "family": "kokoro", "tuned": False, "repeat": 1},
         {"system": "kokoro_tuned", "family": "kokoro", "tuned": True, "repeat": 1}]
    s += [{"system": f"gemini_r{i}", "family": "gemini", "tuned": False, "repeat": i} for i in range(1, cfg.gemini.repeats + 1)]
    return s


def jobs(cfg, items: list[dict], only: list[str] | None = None) -> list[dict]:
    out = []
    for it in items:
        for sy in systems(cfg):
            if only and sy["system"] not in only and sy["family"] not in only: continue
            out.append({**sy, "item": it})
    return out


def job_key(job: dict, cfg) -> str:
    text = job["item"]["text"]
    if job["family"] == "kokoro":
        return K.key(job["system"], text, cfg.kokoro.voice, cfg.kokoro.model, kokoro_tts.settings(cfg, job["tuned"]))
    return K.key(job["system"], text, cfg.gemini.voice, cfg.gemini.model, gemini.settings(cfg), job["repeat"])


def file_name(item_id: str, system: str, variant: str) -> str:
    return f"{item_id}_{system}_{variant}.wav"


def plan(cfg, items, cache: K.Cache, only=None) -> dict:
    todo = [j for j in jobs(cfg, items, only) if cache.get(job_key(j, cfg)) is None]
    return {"total": len(jobs(cfg, items, only)), "to_render": len(todo), "calls": sum(j["family"] == "gemini" for j in todo),
            "kokoro_renders": sum(j["family"] == "kokoro" for j in todo), "characters": sum(len(j["item"]["text"]) for j in todo)}


def render_all(cfg, items, cache: K.Cache, yes=False, only=None) -> dict:
    """Gemini jobs run on a small thread pool (a lock spaces request STARTS by min_interval_s); Kokoro renders in this thread meanwhile. Cache writes and logging stay in this thread."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    p = plan(cfg, items, cache, only); C.guard(p, cfg, yes)
    todo = []
    for j in jobs(cfg, items, only):
        k = job_key(j, cfg); it = j["item"]
        if cache.get(k) is not None:
            cache.log(item=it["id"], system=j["system"], voice=_voice(j, cfg), model=_model(j, cfg), characters=len(it["text"]), cache_hit=True, latency_s=0.0)
        else: todo.append((j, k))
    lock, last = threading.Lock(), [0.0]

    def gem(j):
        with lock:
            wait = cfg.gemini.min_interval_s - (time.time() - last[0])
            if wait > 0: time.sleep(wait)
            last[0] = time.time()
        return gemini.render(j["item"]["text"], cfg)

    def finish(j, k, wav, meta):
        it = j["item"]; cache.put(k, wav); cache.requests += j["family"] == "gemini"
        cache.log(item=it["id"], system=j["system"], voice=_voice(j, cfg), model=_model(j, cfg), settings_hash=C.settings_hash(_settings(j, cfg)), characters=meta["characters"],
                  latency_s=meta["latency_s"], bytes=len(wav), cache_hit=False, api_call=j["family"] == "gemini")

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, cfg.gemini.workers)) as ex:
        futs = {ex.submit(gem, j): (j, k) for j, k in todo if j["family"] == "gemini"}
        for j, k in todo:
            if j["family"] == "kokoro": wav, meta = kokoro_tts.render(j["item"]["text"], cfg, tuned=j["tuned"]); finish(j, k, wav, meta); done += 1
        errors = []
        for f in as_completed(futs):
            j, k = futs[f]
            try: wav, meta = f.result()
            except Exception as e: errors.append(e); continue            # a failed request must not lose the renders that did finish
            finish(j, k, wav, meta); done += 1
    if errors:
        raise gemini.RenderError(f"{len(errors)} of {len(futs)} Gemini renders failed, {done} renders were cached. First error: {errors[0]}")
    return {**p, "rendered": done}


def process_all(cfg, items, cache: K.Cache, work: Path, only=None) -> list[dict]:
    """cached raw render -> mono -> loudness -> full-band file; -> phone file. Returns one row per file pair."""
    fb, ph = work / "audio" / "fullband", work / "audio" / "phone8k"; fb.mkdir(parents=True, exist_ok=True); ph.mkdir(parents=True, exist_ok=True)
    rows = []
    for j in jobs(cfg, items, only):
        raw = cache.get(job_key(j, cfg))
        if raw is None: continue
        it = j["item"]; fbp, php = fb / file_name(it["id"], j["system"], "fullband"), ph / file_name(it["id"], j["system"], "phone8k")
        src = cache.dir / f"{job_key(j, cfg)}.wav"
        if fbp.exists() and php.exists() and min(fbp.stat().st_mtime, php.stat().st_mtime) >= src.stat().st_mtime:        # already built from this render
            rows.append({"item": it["id"], "system": j["system"], "family": j["family"], "fullband": str(fbp), "phone8k": str(php)}); continue
        rawp = work / "raw" / f"{it['id']}_{j['system']}.wav"; rawp.parent.mkdir(parents=True, exist_ok=True); rawp.write_bytes(raw)
        mono = work / "raw" / f"{it['id']}_{j['system']}_mono.wav"; au.to_mono_wav(rawp, mono)
        au.loudnorm(mono, fbp, cfg); au.phone(fbp, php, cfg)
        rows.append({"item": it["id"], "system": j["system"], "family": j["family"], "fullband": str(fbp), "phone8k": str(php)})
    return rows


def _voice(j, cfg): return cfg.kokoro.voice if j["family"] == "kokoro" else cfg.gemini.voice
def _model(j, cfg): return cfg.kokoro.model if j["family"] == "kokoro" else cfg.gemini.model
def _settings(j, cfg): return kokoro_tts.settings(cfg, j["tuned"]) if j["family"] == "kokoro" else gemini.settings(cfg)
