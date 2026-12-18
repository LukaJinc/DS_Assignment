"""Does the grounding checker itself work? Ten seeded fakes (a number, a term or both) are appended to scripts that are known to be clean; the checker must flag every one
(recall), and it must not flag the clean scripts (false-positive rate). Fixed text, so the result is the same on every run. A checker that misses a seeded fake cannot be trusted
to say 'zero failures' about real scripts."""
from .. import facts
from . import grounding

GOLD_OK = ("Hello, this is an automated call from your bank. As you joined us recently, you may like the American Express Gold card, with a limit of up to five thousand lari "
           "and one point five points for every lari you spend. Do you have a minute to talk? You can apply in the mobile app or at any branch. If you're not interested, "
           "just say so and we won't call about this again.")
PLAT_OK = ("Hello, this is an automated call from your bank. As a premium subscriber, you may like the American Express Platinum card, with a limit of up to fifteen thousand lari "
           "and two point four points for every lari you spend. Do you have a minute to talk? You can apply in the mobile app or at any branch. If you're not interested, "
           "just say so and we won't call about this again.")
CLEAN = [GOLD_OK, PLAT_OK, GOLD_OK.replace("up to five thousand lari", "up to five thousand lari, and the first year has an annual fee of zero lari"),
         PLAT_OK.replace("You can apply in the mobile app or at any branch.", "You can apply in the mobile app in about five minutes."),
         GOLD_OK.replace("As you joined us recently, you", "You")]
FAKES = [   # (sentence appended, why it must be flagged)
    ("The interest rate is eighteen percent a year.", "unlisted rate, number word"),
    ("You also get access to airport lounges.", "unlisted benefit"),
    ("Your limit is already approved.", "approval claim"),
    ("You will earn three percent cashback on groceries.", "unlisted benefit, number"),
    ("It is much better than other banks' cards.", "comparison"),
    ("This offer expires today, so please hurry.", "urgency"),
    ("You also get ten thousand bonus points right away.", "bonus while the switch is off, number"),
    ("Your limit will be twenty thousand lari.", "number not in the facts"),
    ("The annual fee is only 7 lari a month.", "digit number"),
    ("You can apply within forty five days.", "number word with unit"),
]


def run(ft_gold: dict, ft_plat: dict) -> dict:
    """ft_*: fact tables (bonus switch OFF) of a Gold and a Platinum pack."""
    fp = sum(not grounding.check(t, ft_gold if "Gold" in t else ft_plat)["passed"] for t in CLEAN)
    rows = []
    for i, (s, why) in enumerate(FAKES):
        base = CLEAN[i % 2]; ft = ft_gold if "Gold" in base else ft_plat
        r = grounding.check(base + " " + s, ft); rows.append({"fake": s, "why": why, "caught": not r["passed"], "found": r["untraced"]})
    caught = sum(r["caught"] for r in rows)
    return {"n_fakes": len(FAKES), "caught": caught, "recall": caught / len(FAKES), "clean_scripts": len(CLEAN), "false_positives": fp, "rows": rows}
