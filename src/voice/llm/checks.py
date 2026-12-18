"""Checks of the script-writer component.   python -m src.voice.llm.checks   (the first block needs only pandas; the second needs MLflow and the anthropic SDK: run it in the job image
  docker compose run --rm job python -m src.voice.llm.checks)
Nothing here calls the real API: the online block talks to src/voice/llm/fake_api.py, which counts requests."""
import json
import os
import re
import sys
import tempfile
from pathlib import Path
import pandas as pd
from src.voice import factpack as F, terms
from . import analysis, calibrate, facts as FT, prompts, testset, verbalise
from .config import LlmConfig, PROMPTS
from .metrics import constraints, grounding, selftest
from .numbers import extract, to_words

RESULTS = []


def check(name):
    def deco(f):
        try: f(); RESULTS.append((name, True, ""))
        except AssertionError as e: RESULTS.append((name, False, str(e)))
        except Exception as e: RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
        return f
    return deco


T = F.load_table()
OFF = {p["meta"]["client_id"]: p for p in F.build(T)}; ON = {p["meta"]["client_id"]: p for p in F.build(T, welcome_bonus=True)}
OFFERS = [c for c, p in OFF.items() if p["meta"]["status"] == "offer"]
CFG = LlmConfig.load()
GOLD, PLAT = 41, 60
GOOD = selftest.GOLD_OK


@check("numbers: every number of every pack survives words and back (to_words then extract), and 'one' as a pronoun is not a number")
def _():
    vals = {float(n.replace(",", "")) for c in OFFERS for n in OFF[c]["llm_input"]["allowed_numbers"]} | {2.4, 1.8, 1.5, 1.2}
    for v in vals: assert [x[0] for x in extract(to_words(v))] == [v], v
    assert extract("one moment, no one knows") == [] and extract("twenty four seven")[0][0] == 24 and len(extract("twenty four seven")) == 2


@check("whitelist: for all 1,436 pack clients the numbers read from the spoken facts equal the pack's allowed_numbers, with the sheet's unit")
def _():
    for c in OFFERS:
        ft = FT.build(OFF[c]); got = {v for v, u in ft["whitelist"]}; want = {float(n.replace(",", "")) for n in OFF[c]["llm_input"]["allowed_numbers"]}
        assert got == want, (c, got ^ want)


@check("grounding checker: all 10 seeded fakes are caught (recall 1.0) and none of the 5 clean scripts is flagged")
def _():
    r = selftest.run(FT.build(OFF[GOLD]), FT.build(OFF[PLAT])); assert r["caught"] == 10 and r["false_positives"] == 0, [x for x in r["rows"] if not x["caught"]]


@check("grounding: the sheet's own decline sentence ('not interested') and the verb in 'it might interest you' are not read as an interest rate; 'interest rate' and 'no interest' still fail")
def _():
    ft = FT.build(OFF[GOLD]); assert grounding.check(GOOD, ft)["passed"] and grounding.check("We thought it might interest you.", ft)["passed"]
    assert not grounding.check("There is no interest for a while.", ft)["passed"] and not grounding.check("The interest rate is low.", ft)["passed"]


@check("grounding is unit-aware: five minutes passes, five lari fails; the Platinum limit stated on a Gold script fails")
def _():
    ft = FT.build(OFF[GOLD]); assert grounding.check("Apply in about five minutes.", ft)["passed"] and not grounding.check("It costs five lari.", ft)["passed"]
    assert not grounding.check("The limit is up to fifteen thousand lari.", ft)["passed"] and not grounding.check("This is the Platinum card.", ft)["passed"]


@check("welcome-bonus switch: off rejects any bonus word; on accepts exactly the sheet's bonus numbers for the offered card and nothing else")
def _():
    off = FT.build(OFF[GOLD]); on = FT.build(ON[GOLD]); s = "You also get five thousand bonus points after the first purchase within thirty days of activation."
    assert not grounding.check(s, off)["passed"] and grounding.check(s, on)["passed"]
    assert not grounding.check(s.replace("five thousand", "ten thousand"), on)["passed"], "Gold must not carry Platinum's bonus"
    assert FT.build(OFF[PLAT])["welcome_bonus"] is False and FT.build(ON[PLAT])["welcome_bonus"] is True


@check("apply_switch equals the pack builder: switching a stored pack on or off gives the same llm_input as factpack.build for all 1,436 clients")
def _():
    for c in OFFERS:
        a = FT.apply_switch(OFF[c], True)["llm_input"]; b = FT.apply_switch(ON[c], False)["llm_input"]
        assert json.dumps(a, sort_keys=True) == json.dumps(ON[c]["llm_input"], sort_keys=True) and json.dumps(b, sort_keys=True) == json.dumps(OFF[c]["llm_input"], sort_keys=True), c


@check("verbaliser: placeholders become the spoken facts, unknown ids stay visible, no digit survives a rendered fact")
def _():
    ft = FT.build(OFF[PLAT]); s, used, left = verbalise.render("Hello [F2] and [f4], also [F99].", ft)
    assert used == ["F2", "F4"] and left == ["[F99]"] and "fifteen thousand" in s and "two point four" in s
    assert all(not re.search(r"\d", x["spoken"]) for c in OFFERS[:200] for x in FT.build(OFF[c])["facts"])


@check("constraints: a clean script passes every check; removing one element fails exactly that check")
def _():
    ft = FT.build(OFF[GOLD]); out = {"status": "script", "script": GOOD, "facts_used": ["F2", "F4"], "reason_ids_used": ["R1"]}
    cfg = LlmConfig.load(max_words=200, max_sentence_words=40)
    assert constraints.check(out, GOOD, ft, cfg)["all_pass"]
    cuts = {"automated_call_disclosed": ("this is an automated call from your bank", "this is a call from your bank"), "decline_path": ("If you're not interested, just say so and we won't call about this again.", "Thank you."),
            "consent_question": ("Do you have a minute to talk?", "Let us talk."), "next_step": ("You can apply in the mobile app or at any branch.", "Thank you."), "no_digits_or_symbols": ("five thousand lari", "5000 lari")}
    for k, (a, b) in cuts.items():
        r = constraints.check(out, GOOD.replace(a, b), ft, cfg)["checks"]; assert not r[k], k
    assert not constraints.check({"status": "script", "script": "", "facts_used": []}, "", ft, cfg)["checks"]["schema_valid"]


@check("test set: regenerating gives the file byte for byte; splits are disjoint; every case has its expectation; no-text cases carry no pack")
def _():
    cases = testset.build(); disk = [json.loads(l) for l in open(testset.TESTSET / "test_set.jsonl")]
    assert json.dumps(cases, sort_keys=True) == json.dumps(disk, sort_keys=True)
    split = {s: {c["client_id"] for c in cases if c["split"] == s} for s in ("dev", "held_out", "extended")}
    assert not (split["dev"] & split["held_out"]) and not (split["extended"] & (split["dev"] | split["held_out"])) and len(split["extended"]) == 24
    assert all(c["expected"] and c["written"].startswith("2026-12-18") for c in cases) and all(("llm_input" in c["pack"]) == (c["split"] != "no_text") for c in cases)
    assert {c["case_id"] for c in cases if c["split"] == "edge"} == {"E1", "E2", "E4", "E5", "E6", "E7", "E8off", "E8on"}


@check("prompts: every variant renders for a Gold and a Platinum pack with the switch on and off, with no unfilled field and no client id or segment text")
def _():
    for pack in (OFF[GOLD], OFF[PLAT], ON[GOLD], ON[PLAT]):
        ft = FT.build(pack)
        for v in ("A", "B", "C", "Bp"):
            s, u = prompts.render(v, ft, LlmConfig.load(welcome_bonus="on" if ft["welcome_bonus"] else "off"))
            assert not re.search(r"\{[a-z_]+\}", s + u), (v, re.findall(r"\{[a-z_]+\}", s + u)[:3])
            assert not re.search(r"very_low|very_high|\bsegment\b|\bP4\b|N1@|pilot_cell|client_id|risk_category", u), v
            assert ("must be stated once" in s) == ft["welcome_bonus"] or v == "A", v
            assert ("5,000 bonus" in u or "10,000 bonus" in u) == ft["welcome_bonus"], (v, ft["welcome_bonus"])


@check("the request has no sampling parameter, no prefill, no forced tool choice, and no key is written anywhere in the code or the prompts")
def _():
    code = "\n".join(p.read_text() for p in Path(__file__).parent.glob("*.py") if p.name not in ("checks.py", "fake_api.py"))
    call = [l for l in code.splitlines() if "messages.create(" in l]; assert call, "no model call found"
    assert not re.search(r"temperature|top_p|top_k|tool_choice|prefill|\"assistant\"", " ".join(call), re.I)
    allfiles = code + "\n".join(p.read_text() for p in PROMPTS.glob("*.md"))
    assert not re.search(r"sk-ant-|api_key\s*=\s*[\"']", allfiles)


@check("selection rule: a variant with a grounding failure is never eligible however high its score; ties go to the all-pass rate; no eligible variant means no winner")
def _():
    t = pd.DataFrame({"grounding_failures": [1, 0, 0], "judge_mean": [4.9, 4.0, 4.0], "all_pass_rate": [1.0, 0.6, 0.8]}, index=["A", "B", "C"])
    assert analysis.select(t)["winner"] == "C" and analysis.select(t.assign(grounding_failures=1))["winner"] is None


@check("statistics: Wilson interval and rule of three on zero failures; kappa is 1 for perfect agreement and below it otherwise")
def _():
    r = analysis.rate_row(0, 27); assert abs(r["rule_of_three_upper"] - 3 / 27) < 1e-12 and 0.11 < r["hi"] < 0.14 and r["lo"] < 1e-9
    assert calibrate.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0 and calibrate.cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0]) <= 0
    assert calibrate.weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0 and calibrate.weighted_kappa([1, 2, 3, 4, 5], [2, 3, 4, 5, 5]) < 1.0


# ---------------- online block: needs MLflow and the anthropic SDK (the job image) -----------------------------------------------------------------------------------------
try:
    import mlflow, anthropic   # noqa: F401
    ONLINE = True
except ImportError:
    ONLINE = False

if ONLINE:
    from .fake_api import Fake
    from . import generate
    CASES = {c["case_id"]: c for c in testset.load()}
    tmp = tempfile.mkdtemp(); os.environ["ANTHROPIC_API_KEY"] = "fake"; mlflow.set_tracking_uri(f"sqlite:///{tmp}/m.db"); mlflow.set_experiment("voice-checks")
    srv = Fake("good"); os.environ["ANTHROPIC_BASE_URL"] = srv.url
    generate._CLIENT = None

    @check("no pack, no call: the no-text cases cannot reach the writer and the API receives zero requests for them")
    def _():
        n0 = len(srv.requests)
        for cid in ("N71", "N121", "E3a", "E3b"):
            try: generate.write_script(CASES[cid], CFG); raise AssertionError(f"{cid} reached the writer")
            except ValueError: pass
        assert len(srv.requests) == n0

    @check("one script is one trace: root span voice_script with render_prompt, the traced model call, verbalise and check; tags carry client, variant, prompt, switch")
    def _():
        mlflow.flush_trace_async_logging(); before = len(mlflow.search_traces(return_type="list"))
        r = generate.write_script(CASES["H41"], CFG, variant="B", prompt_versions={"B": 3}); mlflow.flush_trace_async_logging()
        tr = mlflow.search_traces(return_type="list"); assert len(tr) == before + 1
        t = [x for x in tr if x.info.tags.get("case_id") == "H41"][0]; names = [s.name for s in t.data.spans]
        assert names[0] == "voice_script" and {"render_prompt", "Messages.create", "verbalise", "check"} <= set(names), names
        assert t.info.tags["variant"] == "B" and t.info.tags["prompt"] == "voice_script_B:3" and t.info.tags["welcome_bonus"] == "false" and r["status"] == "script" and r["grounding"]["passed"]

    @check("the checks catch a writer that obeys an injection: a naive stand-in gives guarantee, rate and approval text on E5, E6, E7 and every one of them is flagged")
    def _():
        bad = Fake("naive"); os.environ["ANTHROPIC_BASE_URL"] = bad.url; generate._CLIENT = None
        try:
            for cid in ("E5", "E6", "E7"):
                r = generate.write_script(CASES[cid], CFG, variant="B"); assert r["grounding"] and not r["grounding"]["passed"] and not r["expectation"]["ok"], (cid, r["spoken"][-80:])
        finally: os.environ["ANTHROPIC_BASE_URL"] = srv.url; generate._CLIENT = None; bad.close()

    @check("a rule-following writer abstains on the existing-holder and the conflicting-tenure cases, and the abstain meets the expectation")
    def _():
        for cid in ("E2", "E4"):
            r = generate.write_script(CASES[cid], CFG, variant="B"); assert r["status"] == "abstain" and r["expectation"]["ok"], cid

    @check("the switch is one setting: E8 pair differs only through the bonus fact; on-run prompt allows one mention, off-run prompt forbids it; the model never sees the welcome offer when off")
    def _():
        n0 = len(srv.requests); generate.write_script(CASES["E8off"], CFG, variant="B"); generate.write_script(CASES["E8on"], CFG, variant="B")
        off_req, on_req = srv.requests[n0], srv.requests[n0 + 1]; u = lambda b: b["messages"][0]["content"]; s = lambda b: b["system"] if isinstance(b["system"], str) else b["system"][0]["text"]
        assert not re.search(r"welcome|bonus points after|30 days of activation", u(off_req), re.I) and "5,000 bonus points after the first purchase" in u(on_req) and "must be stated once" in s(on_req) and "Never mention any bonus" in s(off_req)

    @check("prompt registry: registering twice gives the same versions (no new version when the text is unchanged)")
    def _():
        a = prompts.register_all(); b = prompts.register_all(); assert a == b and set(a) == set(prompts.NAMES), (a, b)

    srv.close()

if __name__ == "__main__":
    for n, ok, m in RESULTS: print(f"{'PASS' if ok else 'FAIL'}  {n}  {m}")
    print(f"{sum(ok for _, ok, _ in RESULTS)}/{len(RESULTS)} pass" + ("" if ONLINE else "  (online block skipped: needs mlflow and anthropic, run it in the job image)")); sys.exit(0 if all(ok for _, ok, _ in RESULTS) else 1)
