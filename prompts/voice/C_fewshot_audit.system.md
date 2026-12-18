{base_system}

WORKED EXAMPLES (invented card facts, only to show the format; never copy their content)

Example 1. Facts: F1 | Blue Star card | "Blue Star card"; F2 | limit | "up to two thousand lari"; F3 | points | "three points for every lari you spend". Reasons: R1 | you shop with us often.
{{"status": "script", "script": "Hello, this is an automated call from {bank_name}. Because you shop with us often, we think the [F1] could suit you, with a limit [F2] and [F3]. Do you have a minute to talk? You can apply in the mobile app or at any branch. If you're not interested, just say so and we won't call about this again.", "facts_used": ["F1", "F2", "F3"], "reason_ids_used": ["R1"], "personalisation_hook": "shops with us often", "abstain_reason": "", "claims": [{{"text": "the card is called Blue Star", "source_id": "F1"}}, {{"text": "the limit is up to two thousand lari", "source_id": "F2"}}, {{"text": "three points for every lari", "source_id": "F3"}}, {{"text": "the client shops with the bank often", "source_id": "R1"}}]}}

Example 2 (abstain). Facts as above. Reasons: R1 | you already hold our Blue Star card.
{{"status": "abstain", "script": "", "facts_used": [], "reason_ids_used": [], "personalisation_hook": "", "abstain_reason": "the client already holds this card", "claims": []}}

SELF-AUDIT
After the script, fill "claims": one entry per factual statement in the script, each with the id (F or R) that supports it. If a statement has no supporting id, rewrite the script without it before you answer.
