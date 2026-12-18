"""Settings of the script writer. Defaults first, then environment variables, then explicit overrides (the command line). Every field is logged to MLflow as a param.

The welcome-bonus switch lives here and nowhere else:  VOICE_WELCOME_BONUS=on  (or --welcome-bonus on)  turns the bonus text into a fact the writer may use once, and into numbers
the grounding check accepts. Off (the default, the user's undecided question) means the pack does not hold the bonus at all, so the writer cannot know it exists."""
import os
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from src.voice.config import MENTION_WELCOME_BONUS, REPO

PROMPTS = REPO / "prompts" / "voice"
TESTSET = REPO / "outputs" / "voice" / "testset"
LABELING = REPO / "outputs" / "voice" / "labeling"
SCRIPTS = REPO / "outputs" / "voice" / "scripts"
WORK = Path(os.environ.get("RECSYS_WORK", REPO / ".local" / "work")) / "voice_text"        # raw per-run outputs (git-ignored with .local)

VARIANTS = ("A", "B", "C")
ON = {"on", "true", "1", "yes"}; OFF = {"off", "false", "0", "no"}


def parse_switch(v) -> bool:
    s = str(v).strip().lower()
    if s in ON: return True
    if s in OFF: return False
    raise ValueError(f"welcome bonus switch must be on or off, got {v!r}")


@dataclass
class LlmConfig:
    model: str = "claude-sonnet-5-5"          # writer
    judge_model: str = "claude-opus-5-5"      # a different model from the writer on purpose (self-preference)
    effort: str = "low"                       # output_config.effort; Sonnet 5.5 takes no temperature, top_p or top_k (400), so effort is the only sampling-like knob
    max_tokens: int = 4000                    # adaptive thinking tokens count against it
    bonus_extra_words: int = 15               # extra room when the welcome offer must be stated (its sentence is about this long)
    max_words: int = 100                      # spoken length cap checked after the placeholders are rendered (about 40 s spoken); was 75, then 90 in rounds 1 and 2
    max_sentence_words: int = 22
    variant: str = "B"
    repeats: int = 1
    welcome_bonus: bool = MENTION_WELCOME_BONUS
    bank_name: str = "your bank"              # no bank name exists in the data or the sheet: never invent one
    language: str = "en"

    def word_cap(self, bonus: bool) -> int: return self.max_words + (self.bonus_extra_words if bonus else 0)

    @classmethod
    def load(cls, **over) -> "LlmConfig":
        env = {"model": os.environ.get("VOICE_MODEL"), "effort": os.environ.get("VOICE_EFFORT"), "variant": os.environ.get("VOICE_VARIANT"),
               "welcome_bonus": os.environ.get("VOICE_WELCOME_BONUS"), "bank_name": os.environ.get("VOICE_BANK_NAME")}
        c = cls()
        for k, v in {**env, **over}.items():
            if v is None or v == "": continue
            setattr(c, k, parse_switch(v) if k == "welcome_bonus" else type(getattr(c, k))(v))
        if c.variant not in VARIANTS + ("Bp",): raise ValueError(f"unknown variant {c.variant}")
        return c

    def params(self) -> dict:
        return {k: str(v) for k, v in asdict(self).items()}
