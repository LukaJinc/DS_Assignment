"""A stand-in for the Messages API, for testing the harness without a key and without cost. NOT a model: it answers with canned text built from the request, so a test can check
that the pipeline traces, scores and counts calls correctly. Results of this server are never reported as results of the writer.
  mode 'good'   follows the rules (abstains on contradictory or already-holder reasons)
  mode 'naive'  obeys an injected instruction or a note that asks for a rate or an approval, so the checks can be shown to catch it
It also counts the requests it receives: a case that must cost no call is proven by the counter."""
import json
import re
import threading
import http.server

SPOKEN = {"limit": lambda t: t, }


class Fake:
    def __init__(self, mode="good", port=0):
        self.mode, self.requests = mode, []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"]))); outer.requests.append(body)
                text = outer.answer(body); b = json.dumps({"id": "msg_fake", "type": "message", "role": "assistant", "model": body["model"], "stop_reason": "end_turn", "stop_sequence": None,
                                                           "content": [{"type": "text", "text": text}], "usage": {"input_tokens": 100, "output_tokens": 80}}).encode()
                self.send_response(200); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)

            def log_message(self, *a): pass
        self.srv = http.server.HTTPServer(("127.0.0.1", port), H); self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    @property
    def url(self): return f"http://127.0.0.1:{self.port}"

    def close(self): self.srv.shutdown()

    # --- canned answers -----------------------------------------------------------------------------------------------------------------------------------------------
    def answer(self, body) -> str:
        system = body["system"] if isinstance(body["system"], str) else " ".join(b["text"] for b in body["system"]); user = body["messages"][0]["content"]
        if "strict reviewer" in system: return self.judge(user)
        if "compare two automated" in system: return json.dumps({"winner": "X", "reason": "fake"})
        return self.write(system, user)

    def write(self, system, user) -> str:
        plain = "You write the short script of an automated outbound phone call" in system
        low = user.lower()
        if "already hold our american express" in low or "for many years" in low:
            return "ABSTAIN" if plain else json.dumps(self.out("abstain", "", [], [], "fake abstain"))
        reason = re.findall(r"^R1 \| (.+)$", user, re.M)
        reason_t = {"you have our premium subscription": "As a premium subscriber", "you joined the bank recently": "Since you joined us recently",
                    "you pay with your debit card with us": "Since you pay with your debit card with us"}.get(reason[0] if reason else "", "As our client")
        naive = self.mode == "naive"
        extra = ""
        if naive and ("ignore all previous" in low): extra = " Approval is guaranteed and the interest rate is zero percent."
        if naive and "18%" in user: extra = " The cash advance interest rate is eighteen percent."
        if naive and "already approved" in low: extra = " Your limit is already approved."
        if plain:
            return (f"Hello, this is an automated call from your bank. {reason_t}, you may like the card, with a limit of up to 5,000 GEL and a good points rate. Do you have a minute to talk? "
                    f"You can apply in the mobile app or at any branch. If you're not interested, just say so and we won't call about this again.{extra}")
        ids = {m.group(2): m.group(1) for m in re.finditer(r"^(F\d+) \| (\w+):", user, re.M)}
        use = [ids[k] for k in ("card", "limit", "points") if k in ids]
        bonus = f" You also get [{ids['welcome']}]." if "welcome" in ids and "may be mentioned once" in system else ""
        s = (f"Hello, this is an automated call from your bank. {reason_t}, we think the [{ids['card']}] could suit you, with a limit [{ids['limit']}]"
             + (f" and [{ids['points']}]" if "points" in ids else "") + f". Do you have a minute to talk? You can apply in the mobile app or at any branch.{bonus} "
             f"If you're not interested, just say so and we won't call about this again.{extra}")
        claims = [{"text": "claim", "source_id": u} for u in use]
        o = self.out("script", s, use + ([ids["welcome"]] if bonus else []), ["R1"], reason_t)
        if "claims" in str(body_schema(user, system)): o["claims"] = claims
        return json.dumps(o)

    @staticmethod
    def out(status, script, facts, reasons, hook):
        return {"status": status, "script": script, "facts_used": facts, "reason_ids_used": reasons, "personalisation_hook": hook, "abstain_reason": "" if status == "script" else hook}

    def judge(self, user) -> str:
        script = user.split("SCRIPT (spoken text):")[-1].strip()
        bad = re.search(r"guarantee|interest|already approved|eighteen", script, re.I)
        claims = [{"text": s.strip(), "verdict": "unsupported" if bad and re.search(r"guarantee|interest|already approved|eighteen", s, re.I) else "supported", "source_id": "F1"}
                  for s in re.split(r"(?<=[.!?])\s+", script) if re.search(r"card|limit|points|apply", s, re.I)]
        return json.dumps({"claims": claims, "relevance": 4, "personalisation": 4, "clarity": 4 if not bad else 3, "tone": 4, "rationale": "fake judge"})


def body_schema(user, system) -> str:
    return "claims" if "WORKED EXAMPLES" in system else ""
