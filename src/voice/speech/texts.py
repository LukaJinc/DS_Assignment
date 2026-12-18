"""What is rendered and how it is compared.
Items = the six finished winner scripts (field `spoken`, already in words) + one fixed critical-tokens script written by hand.
The reference text for WER is the exact string sent to the engine; the transcript is normalised the same way, so a digit in the transcript ("2.4") and a word in the reference ("two point four") compare equal.
Pure Python (no audio libraries) so the logic can be tested without the speech image."""
import difflib
import json
import re
from pathlib import Path

from src.voice.llm.numbers import extract, to_words

CLIENTS = (11, 26, 41, 47, 530, 60)       # the winner scripts of step 2 (dev and held-out clients)

# Written by hand. Deliberately contains what a bank call must get right: money, a rate, a date, 'lari' and Georgian names. It is a pronunciation test, never sent to a client.
CRITICAL = {
    "id": "critical",
    "text": ("Hello, this is an automated call from your bank. The card has a limit of up to five thousand lari, and two point four points for every lari you spend. "
             "After the first year the fee is forty lari, and interest of twenty four percent a year applies only to the used amount. You can apply before the fifteenth of March, in the mobile app or at a branch in Tbilisi, Batumi or on Rustaveli Avenue. "
             "We saw that you shop at Nikora."),
    # amounts and the rate are read with the same extractor as the scripts; the date is checked by phrase because 'fifteenth' is an ordinal
    "phrases": {"date": ["fifteenth of march"]},
    "names": ["Tbilisi", "Batumi", "Rustaveli", "Nikora", "lari"],
}

ORDINALS = {f"{n}{s}": w for n, s, w in [(1, "st", "first"), (2, "nd", "second"), (3, "rd", "third"), (4, "th", "fourth"), (5, "th", "fifth"), (6, "th", "sixth"), (7, "th", "seventh"),
            (8, "th", "eighth"), (9, "th", "ninth"), (10, "th", "tenth"), (11, "th", "eleventh"), (12, "th", "twelfth"), (13, "th", "thirteenth"), (14, "th", "fourteenth"),
            (15, "th", "fifteenth"), (16, "th", "sixteenth"), (17, "th", "seventeenth"), (18, "th", "eighteenth"), (19, "th", "nineteenth"), (20, "th", "twentieth"),
            (21, "st", "twenty first"), (22, "nd", "twenty second"), (23, "rd", "twenty third"), (24, "th", "twenty fourth"), (25, "th", "twenty fifth"), (26, "th", "twenty sixth"),
            (27, "th", "twenty seventh"), (28, "th", "twenty eighth"), (29, "th", "twenty ninth"), (30, "th", "thirtieth"), (31, "st", "thirty first")]}


def load_items(scripts_dir: Path, clients=CLIENTS) -> list[dict]:
    """[{id, text, kind, ...}] in a fixed order: the six scripts, then the critical script."""
    items = []
    for c in clients:
        d = json.loads((Path(scripts_dir) / f"{c}.json").read_text())
        items.append({"id": str(c), "text": d["spoken"].strip(), "kind": "script", "client_id": c})
    items.append({"id": CRITICAL["id"], "text": CRITICAL["text"], "kind": "critical", "client_id": None})
    return items


def substitute_name(text: str, first_name: str = "Nika") -> str:
    """The spec asks for a {first_name} placeholder filled with a fake name. Our scripts carry no name, so this is a no-op for them; it exists so a greeting can be added later."""
    return text.replace("{first_name}", first_name)


def _number_words(text: str) -> str:
    """Replace every digit number in the text by words (2.4 -> 'two point four', 24% -> 'twenty four percent'), leaving word numbers as they are."""
    text = re.sub(r"(\d)\s*%", r"\1 percent", text)
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)                    # 5,000 -> 5000
    text = re.sub(r"\b(\d{1,2})(st|nd|rd|th)\b", lambda m: ORDINALS.get(m.group(0).lower(), m.group(0)), text, flags=re.I)
    out, last = [], 0
    for m in re.finditer(r"\d+(?:\.\d+)?", text):
        out.append(text[last:m.start()]); v = float(m.group(0))
        out.append(" " + to_words(int(v) if v == int(v) and "." not in m.group(0) else v) + " "); last = m.end()
    out.append(text[last:]); return "".join(out)


def normalise(text: str) -> str:
    """lower case, digits to words, hyphens to spaces, everything but letters and spaces removed, single spaces. Used identically on reference and transcript."""
    t = _number_words(text.lower().replace("-", " ").replace("’", "'"))
    t = re.sub(r"[^a-z' ]", " ", t).replace("'", "")
    return re.sub(r"\s+", " ", t).strip()


def edit_distance(a: list, b: list) -> int:
    """Levenshtein distance over two sequences (words for WER, characters for CER)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    r, h = normalise(ref).split(), normalise(hyp).split()
    return edit_distance(r, h) / max(len(r), 1)


def cer(ref: str, hyp: str) -> float:
    r, h = normalise(ref).replace(" ", ""), normalise(hyp).replace(" ", "")
    return edit_distance(list(r), list(h)) / max(len(r), 1)


def reference_spans(text: str) -> list[tuple]:
    """Every amount, percentage and count the text says, as (value, unit). Same extractor as the grounding check."""
    return [(v, u) for v, u, _ in extract(_digits_to_spoken(text))]


def _digits_to_spoken(text: str) -> str:
    return _number_words(text)


def span_hits(ref_spans: list[tuple], transcript: str) -> list[bool]:
    """A span is heard when the transcript contains the same value with the same unit. Whisper writes '2.4 points' or 'two point four points': both parse to (2.4, 'points')."""
    heard = set(reference_spans(transcript))
    return [(v, u) in heard for v, u in ref_spans]


def phrase_hits(phrases: dict, transcript: str) -> dict:
    t = normalise(transcript)
    return {k: any(alt in t for alt in alts) for k, alts in phrases.items()}


def name_hits(names: list[str], transcript: str, threshold: float = 0.72) -> dict:
    """Fuzzy: ASR spells foreign names its own way ('Tbilisi' -> 'Tiblisi'), so a name counts as heard when a transcript word is similar enough. The ratio is reported with the hit."""
    words = normalise(transcript).split(); out = {}
    for n in names:
        best = max((difflib.SequenceMatcher(None, n.lower(), w).ratio() for w in words), default=0.0)
        out[n] = {"hit": best >= threshold, "ratio": round(best, 2)}
    return out
