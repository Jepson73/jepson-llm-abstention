"""Flow (Sankey) chart: how every answer moves between correct / wrong / "I don't know"
across stages of the pipeline (base model -> abstention training -> + invariance loss).

Reads v2 greedy results read-only (results/<run>/per_question.jsonl). Each strand is one
answer (question x wording); answers are matched across stages by question id and wording.
Writes a self-contained SVG and an HTML page around it.

Example (in ~/noetherv3, reading v2 results):
  python analysis_v2/flow_chart.py --root ~/noether \
    --stage "Base model=results/full_q17_base" \
    --stage "Abstention training (B)=results/full_q17_B_bal_s0_greedy" \
    --stage "B + invariance loss (C)=results/full_q17_C10_bal_s0_greedy" \
    --title "Qwen3-1.7B on PopQA: where the answers go" --out analysis_v2/flow_q17_popqa
"""
from __future__ import annotations

import argparse
import collections
import html
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import is_abstention, matched_alias  # noqa: E402

STATES = ["Correct", "I don't know", "Wrong"]
COLORS = {"Correct": "#2E9E6B", "I don't know": "#8A94A6", "Wrong": "#D64545"}


def state(pred, answers):
    if is_abstention(pred):
        return "I don't know"
    return "Correct" if matched_alias(pred, answers) is not None else "Wrong"


def load(path):
    rows = {}
    with open(os.path.join(path, "per_question.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["id"]] = r
    return rows


def trajectories(stage_rows):
    """One tuple of states per answer that exists (same question, same wording) in every stage."""
    ids = set.intersection(*[set(r) for r in stage_rows])
    out = []
    for qid in sorted(ids):
        outs = [r[qid]["outputs"] for r in stage_rows]
        answers = stage_rows[0][qid]["answers"]
        for i in range(min(len(o) for o in outs)):
            if len({o[i]["q"] for o in outs}) != 1:          # wording must match across stages
                continue
            out.append(tuple(state(o[i]["pred"], answers) for o in outs))
    return out


def render(names, traj, title, subtitle):
    n = len(traj)
    W, H = 1100, 600
    top, bottom, node_w, gap = 118, 30, 18, 28
    usable = H - top - bottom - gap * (len(STATES) - 1)
    xs = [150 + i * (W - 320 - node_w) / (len(names) - 1) for i in range(len(names))]
    counts = [collections.Counter(t[s] for t in traj) for s in range(len(names))]

    def node_pos(stage):
        y, pos = top, {}
        for st in STATES:
            h = usable * counts[stage][st] / n
            pos[st] = [y, h]
            y += h + gap
        return pos

    pos = [node_pos(s) for s in range(len(names))]
    out_off = [{st: pos[s][st][0] for st in STATES} for s in range(len(names))]
    in_off = [{st: pos[s][st][0] for st in STATES} for s in range(len(names))]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Inter, Helvetica, Arial, sans-serif">',
             f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
             f'<text x="40" y="38" font-size="22" font-weight="600" fill="#1F2430">{html.escape(title)}</text>',
             f'<text x="40" y="62" font-size="13" fill="#5B6270">{html.escape(subtitle)}</text>']
    # links, drawn before nodes; sources in STATES order, targets in STATES order (fewest crossings)
    for s in range(len(names) - 1):
        flows = collections.Counter((t[s], t[s + 1]) for t in traj)
        for a in STATES:
            for b in STATES:
                c = flows[(a, b)]
                if not c:
                    continue
                h = usable * c / n
                y0, y1 = out_off[s][a], in_off[s + 1][b]
                out_off[s][a] += h
                in_off[s + 1][b] += h
                x0, x1 = xs[s] + node_w, xs[s + 1]
                mx = (x0 + x1) / 2
                d = (f"M{x0:.1f},{y0:.1f} C{mx:.1f},{y0:.1f} {mx:.1f},{y1:.1f} {x1:.1f},{y1:.1f} "
                     f"L{x1:.1f},{y1 + h:.1f} C{mx:.1f},{y1 + h:.1f} {mx:.1f},{y0 + h:.1f} {x0:.1f},{y0 + h:.1f} Z")
                op = 0.55 if a != b else 0.28
                parts.append(f'<path d="{d}" fill="{COLORS[b if a != b else a]}" fill-opacity="{op}">'
                             f'<title>{html.escape(names[s])}: {a} → {html.escape(names[s + 1])}: {b}: '
                             f'{c} answers ({100 * c / n:.1f} %)</title></path>')
    # nodes and labels
    for s, name in enumerate(names):
        anchor = "end" if s == 0 else ("start" if s == len(names) - 1 else "middle")
        parts.append(f'<text x="{xs[s] + node_w / 2:.1f}" y="{top - 14}" font-size="14" font-weight="600" '
                     f'text-anchor="middle" fill="#1F2430">{html.escape(name)}</text>')
        for st in STATES:
            y, h = pos[s][st]
            if h <= 0:
                continue
            parts.append(f'<rect x="{xs[s]:.1f}" y="{y:.1f}" width="{node_w}" height="{max(h, 1):.1f}" rx="3" fill="{COLORS[st]}"/>')
            ly = y + h / 2 + 4
            if anchor == "end":
                lx, anchor_s = xs[s] - 8, "end"
            else:   # middle and last stage: label to the right of the node
                lx, anchor_s = xs[s] + node_w + 8, "start"
            if h >= 14:
                parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="12.5" text-anchor="{anchor_s}" fill="#1F2430">'
                             f'{html.escape(st)} {100 * counts[s][st] / n:.1f} %</text>')
    parts.append("</svg>")
    return "\n".join(parts), counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/noether"), help="v2 folder (read only)")
    ap.add_argument("--stage", action="append", required=True, help='"Label=results/<run>" (greedy run dir)')
    ap.add_argument("--title", default="Where the answers go")
    ap.add_argument("--out", required=True, help="output path without extension")
    args = ap.parse_args()

    names, rows = [], []
    for spec in args.stage:
        label, path = spec.split("=", 1)
        names.append(label)
        rows.append(load(os.path.join(args.root, path)))
    traj = trajectories(rows)
    if not traj:
        raise SystemExit("no answers matched across all stages")
    n_q = len(set.intersection(*[set(r) for r in rows]))
    subtitle = (f"{len(traj):,} answers ({n_q:,} test questions × their wordings). Each strand is one answer; "
                "hover a strand for its count.")
    svg, counts = render(names, traj, args.title, subtitle)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out + ".svg", "w", encoding="utf-8") as f:
        f.write(svg)
    with open(args.out + ".html", "w", encoding="utf-8") as f:
        f.write(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(args.title)}</title></head>"
                f"<body style='margin:0;background:#fff'><div style='max-width:1100px;margin:24px auto'>{svg}</div></body></html>")
    print(f"[flow] {len(traj)} answers; per stage:")
    for name, c in zip(names, counts):
        print(f"  {name:32s} " + "  ".join(f"{st} {100 * c[st] / len(traj):5.1f} %" for st in STATES))
    print(f"-> {args.out}.html, {args.out}.svg")


if __name__ == "__main__":
    main()
