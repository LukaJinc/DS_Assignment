"""python -m src.voice.speech.checks   (inside the speech image: docker compose --profile speech run --rm speech python -m src.voice.speech.checks)
Offline: no real request and no key (the end-to-end check downloads the small SQUIM weights once into .local/torch). Engines are the stand-ins of fake_tts.py. `--selftest` breaks the code on purpose and confirms the checks notice."""
import contextlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.voice.speech import audio as au
from src.voice.speech import cache as K
from src.voice.speech import config as C
from src.voice.speech import fake_tts, gemini, kokoro_tts, listening, render, report, score, texts
from src.voice.speech.metrics import asr, prosody, signal as S

FAKE_KEY = "standin-key-0123456789"
CHECKS = []


def check(f): CHECKS.append(f); return f


@contextlib.contextmanager
def env(work: Path, fake=None, kmode="good"):
    old = {k: os.environ.get(k) for k in ("RECSYS_WORK", "GOOGLE_API_KEY", "GEMINI_BASE_URL")}
    os.environ["RECSYS_WORK"] = str(work); os.environ["GOOGLE_API_KEY"] = FAKE_KEY
    os.environ["GEMINI_BASE_URL"] = fake.url if fake else ""
    kokoro_tts.PIPELINE_FACTORY = fake_tts.fake_kokoro_factory(kmode); old_sleep = time.sleep; gemini.time.sleep = lambda s: None
    try: yield
    finally:
        for k, v in old.items(): (os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v))
        kokoro_tts.PIPELINE_FACTORY = None; gemini.time.sleep = old_sleep


def cfg_fast():
    cfg = C.load(); cfg.raw()["gemini"]["min_interval_s"] = 0.0; cfg.raw()["paths"]["work"] = "t"; return cfg


def items_small(n=2):
    it = texts.load_items(C.repo_path("outputs/voice/scripts")); return it[:n] + [it[-1]]


# ---------- text and metrics ----------
@check
def normalisation_equates_digits_and_words():
    N = texts.normalise
    assert N("2.4 points") == N("two point four points"), N("2.4 points")
    assert N("24% a year") == N("twenty four percent a year")
    assert N("the 15th of March") == N("the fifteenth of March")
    assert N("5,000 lari") == N("five thousand lari")
    assert N("Hello, World!") == "hello world"


@check
def wer_and_cer_edge_cases():
    assert texts.wer("a b c d e", "a b c d e") == 0
    assert abs(texts.wer("a b c d e", "a b x d e") - 0.2) < 1e-9
    assert texts.wer("a b c", "") == 1.0
    assert texts.cer("abc", "abd") > 0 and texts.cer("abc", "abc") == 0


@check
def number_spans_need_the_right_value_and_unit():
    ref = "up to five thousand lari and two point four points for every lari"; spans = texts.reference_spans(ref)
    assert (5000.0, "lari") in spans and (2.4, "points") in spans, spans
    assert all(texts.span_hits(spans, "up to 5,000 lari and 2.4 points for every lari"))
    assert texts.span_hits(spans, "up to fifty thousand lari and 2.4 points")[0] is False
    assert texts.span_hits(spans, "up to five thousand points and two point four lari") == [False, False]


@check
def names_are_matched_fuzzily_but_not_loosely():
    h = texts.name_hits(["Tbilisi", "Batumi"], "we cover Tiblisi and Boston")
    assert h["Tbilisi"]["hit"] and not h["Batumi"]["hit"], h


@check
def date_phrase_and_critical_script_contents():
    assert texts.phrase_hits(texts.CRITICAL["phrases"], "before the 15th of March")["date"]
    assert not texts.phrase_hits(texts.CRITICAL["phrases"], "before the fifth of March")["date"]
    c = texts.CRITICAL["text"]; spans = texts.reference_spans(c)
    assert any(u == "percent" for _, u in spans) and any(u == "lari" for _, u in spans), spans
    assert all(n.lower() in c.lower() for n in ("Tbilisi", "Batumi", "Rustaveli", "lari"))


# ---------- cache, guard, keys ----------
@check
def cache_key_changes_with_every_input():
    b = dict(system="s", text="t", voice="v", model="m", settings={"a": 1}, repeat=1); k0 = K.key(**b)
    assert k0 == K.key(**b)
    for f, v in (("system", "x"), ("text", "u"), ("voice", "w"), ("model", "n"), ("settings", {"a": 2}), ("repeat", 2)): assert K.key(**{**b, f: v}) != k0, f


@check
def guard_refuses_above_the_call_limit():
    cfg = C.load()
    C.guard({"calls": cfg.guard.max_calls}, cfg)
    try: C.guard({"calls": cfg.guard.max_calls + 1}, cfg); raise AssertionError("did not stop")
    except SystemExit: pass
    C.guard({"calls": cfg.guard.max_calls + 1}, cfg, yes=True)


@check
def only_gemini_costs_calls_and_a_repeat_is_free():
    with tempfile.TemporaryDirectory() as td, env(Path(td), fake := fake_tts.FakeGemini()):
        cfg = cfg_fast(); cache = K.Cache(C.work_dir(cfg)); items = items_small(2)
        p = render.plan(cfg, items, cache); assert p["calls"] == len(items) * cfg.gemini.repeats, p
        r1 = render.render_all(cfg, items, cache); n1 = len(fake.requests)
        assert n1 == p["calls"] and r1["rendered"] == p["total"], (n1, r1)
        r2 = render.render_all(cfg, items, cache); assert len(fake.requests) == n1 and r2["rendered"] == 0, "second run must be all cache hits"
        assert render.plan(cfg, items, cache)["calls"] == 0; fake.close()


@check
def request_shape_header_and_no_secret_anywhere():
    with tempfile.TemporaryDirectory() as td, env(Path(td), fake := fake_tts.FakeGemini()):
        cfg = cfg_fast(); cache = K.Cache(C.work_dir(cfg)); render.render_all(cfg, items_small(1), cache, only=["gemini"])
        b, h = fake.requests[0], {k.lower(): v for k, v in fake.headers[0].items()}
        ann = b["input"][0]["content"][0]["annotations"][0]
        assert ann == {"type": "speech_metadata", "style": cfg.gemini.style} and b["model"] == cfg.gemini.model
        assert b["generation_config"]["speech_config"][0]["voice"] == cfg.gemini.voice and b["response_format"]["type"] == "audio"
        assert h["x-goog-api-key"] == FAKE_KEY and FAKE_KEY not in json.dumps(b)
        for p in Path(td).rglob("*"):
            if p.is_file(): assert FAKE_KEY.encode() not in p.read_bytes(), f"key found in {p}"
        assert not re.search(r"AIza[0-9A-Za-z_-]{20,}", (C.HERE / "config.yaml").read_text()); fake.close()


@check
def response_parsing_wav_pcm_and_text_only():
    cfg = C.load(); x = fake_tts.synth("hello there my friend"); import base64
    wav = fake_tts.wav_bytes(x); pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    mk = lambda d: {"steps": [{"type": "model_output", "content": [{"type": "audio", "data": base64.b64encode(d).decode()}]}]}
    assert gemini.extract_audio(mk(wav), cfg)[:4] == b"RIFF"
    w = gemini.extract_audio(mk(pcm), cfg); assert w[:4] == b"RIFF" and S.sf.info(__import__("io").BytesIO(w)).samplerate == 24000
    try: gemini.extract_audio({"steps": [{"type": "model_output", "content": [{"type": "text", "text": "no"}]}]}, cfg); raise AssertionError("accepted text")
    except gemini.RenderError: pass


@check
def rate_limit_is_retried_and_other_errors_raise():
    with tempfile.TemporaryDirectory() as td, env(Path(td), fake := fake_tts.FakeGemini(rate_limit_first=1)):
        cfg = cfg_fast(); wav, meta = gemini.render("one two three four", cfg); assert meta["attempts"] == 2 and wav[:4] == b"RIFF"; fake.close()
    with tempfile.TemporaryDirectory() as td, env(Path(td), fake := fake_tts.FakeGemini(rate_limit_first=99)):
        cfg = cfg_fast(); cfg.raw()["gemini"]["max_retries"] = 1
        try: gemini.render("x y", cfg); raise AssertionError("did not raise")
        except gemini.RenderError as e: assert "429" in str(e)
        fake.close()


@check
def daily_quota_stops_at_once_and_keeps_finished_renders():
    with tempfile.TemporaryDirectory() as td, env(Path(td), fake := fake_tts.FakeGemini(daily_limit=4)):
        cfg = cfg_fast(); cfg.raw()["gemini"]["workers"] = 1; cache = K.Cache(C.work_dir(cfg)); items = items_small(2)       # 3 texts x 3 repeats = 9 calls wanted, 4 allowed
        try: render.render_all(cfg, items, cache, only=["gemini"]); raise AssertionError("did not raise")
        except gemini.RenderError as e: assert "5 of 9" in str(e) and "429" in str(e), str(e)
        assert len(fake.requests) == 9, "a per-day cap must not be retried (one request per job)"
        assert render.plan(cfg, items, cache, only=["gemini"])["calls"] == 5, "the 4 finished renders must be cached"; fake.close()


@check
def kokoro_lexicon_only_in_the_tuned_system():
    cfg = C.load(); t = "A branch in Tbilisi, paid in lari."
    assert kokoro_tts.apply_lexicon(t, {}) == t
    tuned = kokoro_tts.apply_lexicon(t, cfg.kokoro.tuned_lexicon.raw()); assert "[Tbilisi](/" in tuned and "[lari](/" in tuned, tuned
    it = {"id": "x", "text": t}; kp, kt = (render.job_key({"family": "kokoro", "system": s, "tuned": tu, "repeat": 1, "item": it}, cfg) for s, tu in (("kokoro_plain", False), ("kokoro_tuned", True)))
    assert kp != kt


# ---------- audio ----------
def _tone(path, rate, seconds, amp, f=440):
    import soundfile as sf
    t = np.arange(int(rate * seconds)) / rate; sf.write(str(path), (amp * np.sin(2 * np.pi * f * t)).astype("float32"), rate, subtype="PCM_16")


@check
def loudness_lands_at_target_for_quiet_and_loud_input():
    cfg = C.load()
    with tempfile.TemporaryDirectory() as td:
        for amp in (0.02, 0.7):
            a, b = Path(td) / "a.wav", Path(td) / "b.wav"; x = fake_tts.synth("one two three four five six seven eight nine ten " * 3) * (amp / 0.25)
            import soundfile as sf; sf.write(str(a), np.clip(x, -1, 1), 24000, subtype="PCM_16"); au.loudnorm(a, b, cfg)
            l = S.lufs(b); assert abs(l - cfg.audio.target_lufs) < 1.5, (amp, l)
            assert sf.info(str(b)).samplerate == 24000 and sf.info(str(b)).channels == 1


@check
def phone_chain_is_8k_band_limited_and_mulaw_quantised():
    import soundfile as sf
    cfg = C.load()
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "a.wav", Path(td) / "p.wav"; rng = np.random.default_rng(0)
        sf.write(str(a), (0.2 * rng.standard_normal(24000 * 3)).astype("float32"), 24000, subtype="PCM_16"); au.phone(a, b, cfg)
        x, sr = sf.read(str(b), dtype="int16"); assert sr == 8000 and x.ndim == 1, (sr, x.shape)
        f = np.fft.rfftfreq(len(x), 1 / sr); p = np.abs(np.fft.rfft(x.astype(float))) ** 2
        inband = p[(f > 500) & (f < 3000)].mean(); low = p[(f > 5) & (f < 150)].mean(); edge = p[f > 3700].mean()
        assert low < inband * 0.05, "bass below 300 Hz must be strongly reduced"; assert edge < inband * 0.1, "above 3.4 kHz must be reduced"
        assert len(np.unique(x)) <= 256, "mu-law leaves at most 256 levels"


@check
def signal_checks_catch_truncation_clipping_and_silence():
    import soundfile as sf
    cfg = C.load(); text = "this is an automated call from your bank about a card " * 3; words = len(text.split())
    with tempfile.TemporaryDirectory() as td:
        out = {}
        for mode in ("good", "truncated", "clipped"):
            p = Path(td) / f"{mode}.wav"; sf.write(str(p), fake_tts.synth(text, mode=mode), 24000, subtype="PCM_16"); out[mode] = S.measure(p, words, cfg)
        assert not out["good"]["duration_off"] and out["good"]["clipped_share"] < 0.001, out["good"]
        assert out["truncated"]["duration_off"] and out["truncated"]["duration_ratio"] < 0.7
        assert out["clipped"]["clipped_share"] > 0.01
        p = Path(td) / "lead.wav"; sf.write(str(p), np.concatenate([np.zeros(24000), fake_tts.synth(text)]), 24000, subtype="PCM_16")
        assert 0.8 < S.measure(p, words, cfg)["lead_silence_s"] < 1.2


@check
def prosody_pauses_and_pitch():
    import soundfile as sf
    cfg = C.load()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a.wav"; t = "one two three. four five six. seven eight nine."; sf.write(str(p), fake_tts.synth(t), 24000, subtype="PCM_16")
        pa = prosody.pacing(p, 9, cfg); assert pa["pauses"] >= 2 and pa["pause_max_s"] >= 0.3 and 100 < pa["wpm"] < 200, pa
        f0 = prosody.median_f0(p); assert f0 and cfg.target.female_f0_hz[0] <= f0 <= cfg.target.female_f0_hz[1], f0


# ---------- pipeline, scoring, selection, listening ----------
@check
def end_to_end_naming_scoring_and_truncation_flag():
    with tempfile.TemporaryDirectory() as td, env(Path(td), fake := fake_tts.FakeGemini()):
        cfg = cfg_fast(); cfg.raw()["gemini"]["repeats"] = 2; cache = K.Cache(C.work_dir(cfg)); items = items_small(1); work = C.work_dir(cfg)
        render.render_all(cfg, items, cache); rows = render.process_all(cfg, items, cache, work)
        pat = re.compile(r"^(\d+|critical)_(kokoro_plain|kokoro_tuned|gemini_r\d)_(fullband|phone8k)\.wav$")
        files = list((work / "audio").rglob("*.wav")); assert len(files) == 2 * len(items) * 4 and all(pat.match(f.name) for f in files), [f.name for f in files][:3]
        text_of = {i["id"]: i["text"] for i in items}; orig = asr.transcribe
        asr.transcribe = lambda path, cfg: text_of[Path(path).stem.split("_")[0]]
        try: df = score.score_all(cfg, items, work)
        finally: asr.transcribe = orig
        assert (df.wer == 0).all() and df.tail_heard.all() and not df.truncated.any() and (df.spans_heard == df.spans_total).all()
        asr.transcribe = lambda path, cfg: " ".join(text_of[Path(path).stem.split("_")[0]].split()[:12])        # a transcript that stops early
        try: d2 = score.score_all(cfg, items, work)
        finally: asr.transcribe = orig
        assert d2.truncated.all() and (d2.wer > 0.3).all(); fake.close()


@check
def whisper_transcripts_are_cached_by_audio_and_settings():
    import soundfile as sf
    with tempfile.TemporaryDirectory() as td, env(Path(td)):
        cfg = cfg_fast(); calls = []

        class Seg:
            text = " hello there "

        class M:
            def transcribe(self, audio, **kw): calls.append(len(audio)); return [Seg()], None
        asr.MODEL_FACTORY = lambda c: M()
        try:
            p, q = Path(td) / "a.wav", Path(td) / "b.wav"; sf.write(str(p), fake_tts.synth("one two three"), 24000, subtype="PCM_16"); sf.write(str(q), fake_tts.synth("one two three four"), 24000, subtype="PCM_16")
            assert asr.transcribe(p, cfg) == "hello there" and len(calls) == 1
            assert asr.transcribe(p, cfg) == "hello there" and len(calls) == 1, "same audio must not call the model again"
            asr.transcribe(q, cfg); assert len(calls) == 2, "different audio must"
            cfg.raw()["whisper"]["beam_size"] = 5; asr.transcribe(p, cfg); assert len(calls) == 3, "different settings must"
            assert calls[0] == int(len(fake_tts.synth("one two three")) / 24000 * 16000) or abs(calls[0] - len(fake_tts.synth("one two three")) * 2 / 3) < 5, "model must get 16 kHz audio"
        finally: asr.MODEL_FACTORY = None


@check
def process_skips_up_to_date_files_and_scoring_never_loads_squim():
    import soundfile as sf
    from src.voice.speech.metrics import mos
    with tempfile.TemporaryDirectory() as td, env(Path(td)):
        cfg = cfg_fast(); cache = K.Cache(C.work_dir(cfg)); items = items_small(1); work = C.work_dir(cfg)
        render.render_all(cfg, items, cache, only=["kokoro"]); render.process_all(cfg, items, cache, work)
        f = next((work / "audio" / "phone8k").glob("*.wav")); m1 = f.stat().st_mtime_ns; time.sleep(0.05)
        render.process_all(cfg, items, cache, work); assert f.stat().st_mtime_ns == m1, "second process must not rebuild"
        assert "m" not in mos._S and "err" not in mos._S, "SQUIM must not be loaded by processing"


def _df(rows):
    base = dict(variant="fullband", truncated=False, clipped=False, glitch=False, duration_off=False, wer=0.0, wer_rel_floor=0.0, spans_total=10, spans_heard=10, cer=0.0, names_heard=0, names_total=0,
                wpm=150, duration_ratio=1.0, f0_median_hz=200, squim_pesq=None, item="1", system="x", family="x", duration_s=10)
    return pd.DataFrame([{**base, **r} for r in rows])


@check
def selection_rule_filters_ties_and_orders():
    cfg = C.load()
    def mk(fam, acc, rel, **flags):
        h = int(round(acc * 100)); sy = fam + ("_r1" if fam == "gemini" else "")
        return [dict(family=fam, system=sy, variant="fullband", **flags), dict(family=fam, system=sy, variant="phone8k", spans_total=100, spans_heard=h, wer_rel_floor=rel)]
    d = _df(mk("a", 0.90, 0.05) + mk("b", 0.99, 0.02) + mk("c", 0.99, 0.08))
    assert report.select(d, cfg)["winner"] == "b"                                    # best spans wins; b and c tie, lower WER relative to the floor decides
    d = _df(mk("a", 0.95, 0.05) + mk("b", 0.96, 0.09))
    assert report.select(d, cfg)["winner"] == "a"                                    # 0.01 apart is within span_tie: a tie, so the lower WER relative to the floor wins
    d = _df(mk("a", 0.95, 0.05) + mk("b", 0.99, 0.09))
    assert report.select(d, cfg)["winner"] == "b"
    d = _df(mk("a", 0.50, 0.05) + mk("b", 0.99, 0.02, truncated=True))
    s = report.select(d, cfg); assert s["winner"] == "a" and "truncated" in s["why_not"]["b"]
    assert report.select(_df(mk("a", 0.9, 0, clipped=True) + mk("b", 0.9, 0, glitch=True)), cfg)["winner"] is None


@check
def selection_uses_only_texts_every_configuration_has():
    cfg = C.load()
    def mk(fam, item, heard, total=10): return [dict(family=fam, system=fam, item=item, variant="fullband"), dict(family=fam, system=fam, item=item, variant="phone8k", spans_total=total, spans_heard=heard)]
    d = _df(mk("kokoro", "1", 9) + mk("kokoro", "critical", 1) + mk("gemini", "1", 10))          # kokoro is bad on 'critical' only; gemini never saw it
    m = report.matched(d); assert set(m.item) == {"1"}, set(m.item)
    assert report.select(m, cfg)["winner"] == "gemini"
    assert report.summary(m).set_index("config").loc["kokoro", "spans"] == 10, "the text gemini lacks must not enter kokoro's pooled count"


@check
def listening_pack_is_blind_and_complete():
    with tempfile.TemporaryDirectory() as td:
        work, out = Path(td) / "w", Path(td) / "o"; (work / "audio" / "phone8k").mkdir(parents=True); cfg = C.load()
        for item in cfg.decision.listening_items:
            for sy in ("kokoro_plain", "kokoro_tuned", "gemini_r1"): _tone(work / "audio" / "phone8k" / f"{item}_{sy}_phone8k.wav", 8000, 0.5, 0.1)
        kp = listening.build(cfg, work, out); key = pd.read_csv(kp)
        files = sorted(p.name for p in out.glob("*.wav")); assert files == [f"S{i:02d}.wav" for i in range(1, 10)], files
        assert not kp.is_relative_to(out); blob = (out / "ratings_template.csv").read_text().lower()
        assert not any(s in blob for s in ("kokoro", "gemini")), "template must not name systems"
        assert list(key.system) != sorted(key.system), "order must be shuffled"


def run(selected=None) -> int:
    failed = []
    for f in CHECKS:
        try: f(); print("PASS", f.__name__)
        except Exception as e: failed.append(f.__name__); print("FAIL", f.__name__, "->", f"{type(e).__name__}: {str(e)[:200]}")
    print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} pass"); return len(failed)


MUTATIONS = {
    "wer always zero": (texts, "wer", lambda ref, hyp: 0.0),
    "span hits always true": (texts, "span_hits", lambda spans, tr: [True] * len(spans)),
    "normalise = lower only": (texts, "normalise", lambda t: t.lower()),
    "guard never stops": (C, "guard", lambda plan, cfg, yes=False: None),
    "cache key ignores repeat": (K, "key", lambda system, text, voice, model, settings, repeat=1: K.hashlib.sha256(json.dumps([system, text, voice, model, settings]).encode()).hexdigest()),
    "lexicon does nothing": (kokoro_tts, "apply_lexicon", lambda text, lex: text),
    "phone skips the codec": (au, "phone", lambda src, dst, cfg: au.loudnorm(src, dst, cfg)),
    "pcm not wrapped": (au, "wrap_pcm", lambda raw, rate=24000, channels=1, width=2: raw),
    "measure never flags": (S, "measure", lambda path, words, cfg: {"sample_rate": 24000, "duration_s": 1, "expected_s": 1, "duration_ratio": 1.0, "clipped_share": 0.0, "peak_dbfs": -3, "lead_silence_s": 0, "trail_silence_s": 0, "lufs": -16, "duration_off": False}),
    "select ignores flags": (report, "select", lambda df, cfg: {"winner": "a", "eligible": ["a"], "why_not": {"a": []}}),
}


def selftest() -> int:
    caught = 0
    for name, (mod, attr, bad) in MUTATIONS.items():
        good = getattr(mod, attr); setattr(mod, attr, bad)
        try:
            with contextlib.redirect_stdout(open(os.devnull, "w")): n = run()
        finally: setattr(mod, attr, good)
        print(("caught " if n else "MISSED "), name); caught += bool(n)
    print(f"{caught}/{len(MUTATIONS)} mutations caught"); return len(MUTATIONS) - caught


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv else run())
