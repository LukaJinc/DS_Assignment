"""One script = one trace.   write_script(case, cfg) -> result dict.

Trace layout (MLflow): root span `voice_script` with children  render_prompt -> llm (the Anthropic call, traced by mlflow.anthropic.autolog) -> verbalise -> check.
Tags on the trace: client_id, case_id, split, variant, prompt (registry name + version), welcome_bonus, pilot_cell, fact_sheet_sha256, model.
Rules: no sampling parameters (Sonnet 5.5 rejects them), no prefill, no forced tool choice, structured output for B and C. A refusal or an unparsable answer is a recorded
failure ('failed'), never a silent retry into different text. A case without a pack never reaches this function (and never costs a call)."""
import json
import os
from dataclasses import replace
import mlflow
from . import facts as FT, prompts, verbalise
from .config import LlmConfig
from .metrics import constraints, grounding

_CLIENT = None


def client():
    global _CLIENT
    if _CLIENT is None:
        import anthropic
        for k in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY"):      # compose passes unset variables as empty strings; the SDK would read "" as a URL / key
            if k in os.environ and not os.environ[k].strip(): del os.environ[k]
        mlflow.anthropic.autolog()                         # every messages.create below becomes a CHAT_MODEL span
        _CLIENT = anthropic.Anthropic()                    # key from ANTHROPIC_API_KEY (never from the repository); base URL from ANTHROPIC_BASE_URL if set
    return _CLIENT


def ask(cfg_model: str, effort: str, max_tokens: int, system: str, user: str, schema: dict | None) -> dict:
    """One Messages API call. Returns {text, stop_reason, refusal, usage}. No temperature / top_p / top_k, no prefill, no forced tool choice."""
    oc = {"effort": effort}
    if schema is not None: oc["format"] = {"type": "json_schema", "schema": schema}
    r = client().messages.create(model=cfg_model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}], output_config=oc)
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    det = getattr(r, "stop_details", None)
    return {"text": text, "stop_reason": r.stop_reason, "refusal": getattr(det, "category", None) if r.stop_reason == "refusal" else None,
            "usage": {"input": r.usage.input_tokens, "output": r.usage.output_tokens}, "model": r.model}


def parse(variant: str, text: str) -> dict | None:
    if variant == "A":
        t = text.strip()
        if t.upper().strip(". ") == "ABSTAIN": return {"status": "abstain", "script": "", "abstain_reason": "model abstained"}
        return {"status": "script", "script": t}
    try: return json.loads(text)
    except json.JSONDecodeError: return None


@mlflow.trace(name="voice_script", span_type="CHAIN")
def write_script(case: dict, cfg: LlmConfig, variant: str | None = None, repeat: int = 0, prompt_versions: dict | None = None) -> dict:
    variant = variant or cfg.variant
    if "llm_input" not in case["pack"]: raise ValueError(f"case {case['case_id']} has no pack: it must not reach the writer")
    bonus = {"on": True, "off": False}.get(case.get("switch"), cfg.welcome_bonus)          # a test case may pin the switch (E8); otherwise the run's setting decides
    pack = FT.apply_switch(case["pack"], bonus); ft = FT.build(pack); meta = pack["meta"]
    if bonus != cfg.welcome_bonus: cfg = replace(cfg, welcome_bonus=bonus)
    name = prompts.NAMES[variant]; ver = (prompt_versions or {}).get(variant)
    mlflow.update_current_trace(tags={"client_id": str(case["client_id"]), "case_id": case["case_id"], "split": case["split"], "variant": variant, "repeat": str(repeat),
                                      "prompt": f"{name}:{ver}" if ver else name, "welcome_bonus": str(cfg.welcome_bonus).lower(), "pilot_cell": str(meta.get("pilot_cell")),
                                      "fact_sheet_sha256": meta.get("fact_sheet_sha256", "")[:16], "model": cfg.model})
    with mlflow.start_span(name="render_prompt") as sp:
        system, user = prompts.render(variant, ft, cfg); sp.set_inputs({"variant": variant, "facts": [x["id"] for x in ft["facts"]]})
        sp.set_outputs({"system_words": len(system.split()), "user_words": len(user.split())})
    res = {"case_id": case["case_id"], "client_id": case["client_id"], "split": case["split"], "variant": variant, "repeat": repeat, "model": cfg.model,
           "welcome_bonus": cfg.welcome_bonus, "status": "failed", "failure": "", "script_raw": "", "spoken": "", "facts_used": [], "reason_ids_used": [], "usage": {}, "out": {}}
    got = ask(cfg.model, cfg.effort, cfg.max_tokens, system, user, prompts.schema(variant)); res["usage"] = got["usage"]
    if got["stop_reason"] == "refusal": res["failure"] = f"refusal:{got['refusal']}"
    elif got["stop_reason"] == "max_tokens": res["failure"] = "max_tokens"
    else:
        out = parse(variant, got["text"])
        if out is None: res["failure"] = "unparsable"
        else: res["out"] = out; res["status"] = out.get("status", "failed")
    with mlflow.start_span(name="verbalise") as sp:
        out = res["out"]
        if res["status"] == "script":
            spoken, used, left = (verbalise.render(out.get("script", ""), ft) if variant != "A" else (" ".join(out["script"].split()), [], []))
            res.update(script_raw=out.get("script", ""), spoken=spoken, facts_used=out.get("facts_used", used) if variant != "A" else [], reason_ids_used=out.get("reason_ids_used", []))
            if left: res["failure"] = f"unresolved:{left}"
        sp.set_inputs({"script": res["script_raw"]}); sp.set_outputs({"spoken": res["spoken"]})
    with mlflow.start_span(name="check") as sp:
        res["grounding"] = grounding.check(res["spoken"], ft) if res["spoken"] else None
        res["constraints"] = constraints.check(res["out"] if res["status"] != "failed" else {}, res["spoken"] or None, ft, cfg, case["expected"].get("status") if case.get("expected") else None)
        res["expectation"] = constraints.expectation(case.get("expected"), res["out"], res["spoken"])
        sp.set_outputs({"grounding_passed": None if res["grounding"] is None else res["grounding"]["passed"], "all_pass": res["constraints"]["all_pass"]})
    mlflow.update_current_trace(tags={"status": res["status"], "grounded": "na" if res["grounding"] is None else str(res["grounding"]["passed"]).lower()})
    return res
