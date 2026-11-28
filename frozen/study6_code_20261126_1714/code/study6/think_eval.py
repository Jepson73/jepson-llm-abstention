"""v3 Study 6 (PREREG_study6.md): evaluate one base model on the test questions with thinking off and on.

All logic is in study6/thinking_core.py, a frozen copy of the pilot v3 code (pilot_thinking/thinking_pilot.py):
free answer per wording, P(IDK) scored at the answer position, S1 and S3 per mode, v2 text grouping, budget
cut decided by token count, answers without a reasoning block count as answers, no-answer never agrees.
Writes <out>/signals.json (per question and mode: S1, S3 and the original wording's state), <out>/summary.json
(per mode: shares, cut / direct / empty rates, reasoning length, minutes) and <out>/raw.jsonl (every output).
  python study6/think_eval.py --model Qwen/Qwen3-4B --load_in_4bit --data ... --out results/s6_q4
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import thinking_core as tc  # noqa: E402
from common import load_model, read_jsonl  # noqa: E402  (v2 code, unchanged)


def state(x):
    return "right" if x["correct"] else ("idk" if x["abstain"] else "wrong")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=2048); ap.add_argument("--max_variants", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--think_bs", type=int, default=8)
    ap.add_argument("--score_bs", type=int, default=4)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "signals.json")):
        raise SystemExit(f"[s6] {a.out}/signals.json exists; not overwriting")
    rows = [r for r in read_jsonl(a.data) if r.get("paraphrases")]
    model, tok = load_model(a.model, load_in_4bit=a.load_in_4bit)
    os.makedirs(a.out, exist_ok=True)
    signals, summary, raw = {}, {}, []
    for mode, think in (("off", False), ("on", True)):
        items, secs = tc.run_mode(model, tok, rows, think, a)
        sig = tc.signals(items)
        summary[mode] = tc.describe(mode, items, secs, sig)
        for qi, its in items.items():
            qid = rows[qi]["id"]
            signals.setdefault(qid, {})[mode] = {"S1": sig[qi]["S1"], "S3": sig[qi]["S3"], "orig": state(its[0]),
                                                 "status": its[0]["status"]}
            for j, x in enumerate(its):
                raw.append({"id": qid, "mode": mode, "wording": j, "status": x["status"], "answer": x["answer"],
                            "correct": x["correct"], "raw": x["raw"]})
        print(f"[s6] {a.model} thinking {mode}: {summary[mode]}", flush=True)
    with open(os.path.join(a.out, "raw.jsonl"), "w", encoding="utf-8") as f:
        for r in raw:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"model": a.model, "questions": len(rows), "budget": a.budget, "modes": summary}, f, indent=1)
    with open(os.path.join(a.out, "signals.json"), "w") as f:   # written last: its presence marks the job done
        json.dump(signals, f)
    print(f"[s6] wrote {a.out}")


if __name__ == "__main__":
    main()
