"""`python -m src.voice.build_all`: fact packs for every client in a pilot cell (data/outputs/voice/factpacks.jsonl) and for the demo clients (outputs/voice/demo/<client_id>.json).
Without an arms table every cell client gets a pack with arm 'unassigned'; the real run passes the call arm of pilot/assignment (`arms=`)."""
import json
import pandas as pd
from . import demo, factpack
from .config import OUT, DEMO


def main():
    t = factpack.load_table()
    packs = factpack.build(t)
    with open(OUT / "factpacks.jsonl", "w") as f:
        for p in packs: f.write(factpack.canonical(p) + "\n")
    ids = demo.pick(t); by = {p["meta"]["client_id"]: p for p in packs}
    DEMO.mkdir(parents=True, exist_ok=True)
    for old in DEMO.glob("*.json"): old.unlink()
    for cid in ids:
        meta = dict(by[cid]["meta"]); meta["demo_role"] = "edge case: no text" if meta["status"] != "offer" else "demo client"
        if meta["status"] == "offer": meta["arm"] = "call (demo draw, pilot id 'demo')"
        (DEMO / f"{cid}.json").write_text(json.dumps({**by[cid], "meta": meta}, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    s = pd.Series([p["meta"]["status"] for p in packs]).value_counts().to_dict()
    print(f"{len(packs)} records {s}; demo clients {ids}")


if __name__ == "__main__":
    main()
