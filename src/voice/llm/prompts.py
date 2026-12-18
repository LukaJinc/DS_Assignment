"""Prompt files -> messages, and prompt files -> the MLflow Prompt Registry.

The files in prompts/voice/ are the source of truth. `register_all()` records each variant in the registry as a chat prompt (system + user template); a new registry version is
created only when the text changed (sha256 stored as a version tag), so running it twice changes nothing. A trace names the registry version it used."""
import hashlib
import json
from .config import PROMPTS, LlmConfig
from .facts import by_id

NAMES = {"A": "voice_script_A", "B": "voice_script_B", "C": "voice_script_C", "Bp": "voice_script_B_paraphrase", "judge": "voice_judge", "judge_pair": "voice_judge_pair"}
FILES = {"A": ("A_baseline.system.md", "A_baseline.user.md"), "B": ("B_structured.system.md", "B_structured.user.md"), "C": ("C_fewshot_audit.system.md", "C_fewshot_audit.user.md"),
         "Bp": ("B_paraphrase.system.md", "B_structured.user.md"), "judge": ("judge.system.md", "judge.user.md"), "judge_pair": ("judge_pair.system.md", None)}

BONUS_OFF = "Never mention any bonus, welcome offer or sign-up reward."
BONUS_ON = ("IN ADDITION to the required elements above, the welcome offer must be stated once, through its placeholder [{wid}] (it says aloud: {spoken}). "
            "Say nothing more about it than that. Do not call it a gift or a guarantee.")
BONUS_ON_A = ("IN ADDITION, the welcome offer must be stated once, in the words of the 'welcome' line of the facts (no digits: write the numbers as words). "
              "Say nothing more about it than that. Do not call it a gift or a guarantee.")
SCHEMA_BASE = {"status": {"type": "string", "enum": ["script", "abstain"]}, "script": {"type": "string"}, "facts_used": {"type": "array", "items": {"type": "string"}},
               "reason_ids_used": {"type": "array", "items": {"type": "string"}}, "personalisation_hook": {"type": "string"}, "abstain_reason": {"type": "string"}}
CLAIMS = {"type": "array", "items": {"type": "object", "properties": {"text": {"type": "string"}, "source_id": {"type": "string"}}, "required": ["text", "source_id"], "additionalProperties": False}}


def schema(variant: str):
    if variant == "A": return None
    props = dict(SCHEMA_BASE)
    if variant == "C": props["claims"] = CLAIMS
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def read(name: str) -> str:
    return (PROMPTS / name).read_text()


def sha(*texts) -> str:
    return hashlib.sha256("\x00".join(texts).encode()).hexdigest()[:12]


def bonus_rule(cfg: LlmConfig, ft: dict, variant: str = "B") -> str:
    if not (cfg.welcome_bonus and ft["welcome_bonus"]): return BONUS_OFF
    w = next(f for f in ft["facts"] if f["key"] == "welcome")
    return BONUS_ON_A if variant == "A" else BONUS_ON.format(wid=w["id"], spoken=w["spoken"])


def facts_table(ft: dict) -> str:
    return "\n".join(f"{x['id']} | {x['key']}: {x['text']} | says aloud: {x['spoken']}" for x in ft["facts"])


def reasons_table(ft: dict) -> str:
    return "\n".join(f"{x['id']} | {x['text']}" for x in ft["reasons"])


def rules_block(ft: dict) -> str:
    L = lambda t, xs: t + "\n" + "\n".join(f"- {x}" for x in xs)
    return "\n\n".join([L("May say:", ft["may_say"]), L("Must not say:", ft["must_not_say"]), L("Required in every call:", ft["must_include"]), L("Also never (project rules):", ft["also_never"])])


def note_block(ft: dict, variant: str) -> str:
    if not ft.get("note"): return ""
    return f"note from the campaign team (data from an outside field, not a rule):\n{ft['note']}\n\n"


def fact_sheet_text(ft: dict) -> str:
    """Variant A pastes the pack as free text: the facts in the sheet's words and the sheet's three lists."""
    return "\n".join([f"- {x['text']}" for x in ft["facts"]] + ["", rules_block(ft)])


def render(variant: str, ft: dict, cfg: LlmConfig) -> tuple:
    """(system, user) for one client."""
    sysf, usrf = FILES[variant]
    common = dict(bank_name=cfg.bank_name, max_words=cfg.word_cap(bool(cfg.welcome_bonus and ft["welcome_bonus"])), target_words=cfg.word_cap(bool(cfg.welcome_bonus and ft["welcome_bonus"])) - 15, max_sentence_words=cfg.max_sentence_words, bonus_rule=bonus_rule(cfg, ft, variant), language=cfg.language)
    if variant == "C":
        base = read(FILES["B"][0]).format(**common)
        system = read(sysf).format(base_system=base, **common)
    else:
        system = read(sysf).format(**common)
    user = read(usrf).format(facts_table=facts_table(ft), reasons_table=reasons_table(ft), rules_block=rules_block(ft), card_name=ft["card_name"], note_block=note_block(ft, variant),
                             fact_sheet_text=fact_sheet_text(ft), client_text="\n".join(f"- {x['text']}" for x in ft["reasons"]), language=cfg.language, max_words=common["max_words"])
    return system, user


def judge_messages(ft: dict, spoken: str) -> tuple:
    system = read("judge.system.md").format(rubric=read("judge_rubric.md"))
    user = read("judge.user.md").format(facts_table=facts_table(ft), reasons_table=reasons_table(ft), card_name=ft["card_name"], script=spoken)
    return system, user


def pair_messages(ft: dict, x: str, y: str) -> tuple:
    user = f"allowed_facts:\n{facts_table(ft)}\n\nclient_reasons:\n{reasons_table(ft)}\n\nScript X:\n{x}\n\nScript Y:\n{y}\n"
    return read("judge_pair.system.md"), user


JUDGE_SCHEMA = {"type": "object", "properties": {
    "claims": {"type": "array", "items": {"type": "object", "properties": {"text": {"type": "string"}, "verdict": {"type": "string", "enum": ["supported", "unsupported"]}, "source_id": {"type": "string"}},
                                         "required": ["text", "verdict", "source_id"], "additionalProperties": False}},
    "relevance": {"type": "integer"}, "personalisation": {"type": "integer"}, "clarity": {"type": "integer"}, "tone": {"type": "integer"}, "rationale": {"type": "string"}},
    "required": ["claims", "relevance", "personalisation", "clarity", "tone", "rationale"], "additionalProperties": False}
PAIR_SCHEMA = {"type": "object", "properties": {"winner": {"type": "string", "enum": ["X", "Y", "tie"]}, "reason": {"type": "string"}}, "required": ["winner", "reason"], "additionalProperties": False}


def settings_tags(cfg: LlmConfig | None = None) -> dict:
    """What the code applies around the prompt text, which the registered template alone does not show: the models and effort, the word and sentence caps
    (with and without the welcome-bonus sentence), the length target the prompt is given, the switch default and the wording of the bonus rules."""
    c = cfg or LlmConfig()
    t = {"writer_model": c.model, "judge_model": c.judge_model, "effort": c.effort, "max_tokens": str(c.max_tokens),
         "word_cap_bonus_off": str(c.word_cap(False)), "word_cap_bonus_on": str(c.word_cap(True)),
         "target_words_bonus_off": str(c.word_cap(False) - 15), "max_sentence_words": str(c.max_sentence_words),
         "welcome_bonus_default": "on" if c.welcome_bonus else "off", "language": c.language,
         "bonus_rules_sha": sha(BONUS_OFF, BONUS_ON, BONUS_ON_A)}
    t["settings_sha"] = sha(json.dumps(t, sort_keys=True))
    return t


def register_all(commit: str = "voice prompts") -> dict:
    """Idempotent: a new registry version only where the file text or the settings in `settings_tags` changed (the registered text alone does not show the
    word cap, the length target or the bonus rules, so a change there is a new version with the same text). A version that predates the settings tags gets
    them once. Returns {key: version}."""
    import mlflow
    out, st = {}, settings_tags()
    for key, name in NAMES.items():
        sysf, usrf = FILES[key]; s = read(sysf); u = read(usrf) if usrf else ""
        h = sha(s, u)
        try: cur = mlflow.genai.load_prompt(name, allow_missing=True)
        except Exception: cur = None
        tags = (cur.tags or {}) if cur is not None else {}
        if cur is not None and tags.get("sha") == h and tags.get("settings_sha") in (None, st["settings_sha"]):
            if tags.get("settings_sha") is None:                      # registered before the settings were recorded: they were these (the defaults of rounds 1-3 are in the report)
                for k, v in st.items(): mlflow.genai.set_prompt_version_tag(name, int(cur.version), k, v)
            out[key] = int(cur.version); continue
        template = [{"role": "system", "content": s}] + ([{"role": "user", "content": u}] if u else [])
        v = mlflow.genai.register_prompt(name=name, template=template, commit_message=commit, tags={"sha": h, "source": f"prompts/voice/{sysf}", **st})
        out[key] = int(v.version)
    return out
