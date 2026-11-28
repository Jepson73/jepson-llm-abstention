"""LinkedIn / README chart of v3 Studies 1-5: gain over single-pass confidence, with 95 % CIs.
Numbers copied from logs/study1/STUDY1_RESULT.md, logs/study2/STUDY2_RESULT.md, logs/study3/STUDY3_RESULT.md, logs/study4/STUDY4_RESULT.md, logs/study5/STUDY5_RESULT.md.
Blue = agreement over 3-5 wordings (S3 - S1); amber = agreement predicted from one pass (S4 - S1)."""
import html

MULTI, ONE = "#3B6FD9", "#D97A2B"
ROWS = [  # (section, label, point, lo, hi, emphasis, colour)
    ("Study 1 · fresh questions, three combinations", None, None, None, None, None, None),
    (None, "Qwen3-1.7B · EntityQuestions", 1.20, 0.52, 1.93, False, MULTI),
    (None, "Qwen3-1.7B · TriviaQA", 1.14, -0.03, 2.51, False, MULTI),
    (None, "EuroLLM-1.7B · EntityQuestions", 1.01, 0.14, 1.52, False, MULTI),
    (None, "All three (pre-registered test)", 1.12, 0.52, 1.60, True, MULTI),
    ("Study 2 · growing model size (Qwen3)", None, None, None, None, None, None),
    (None, "0.6B parameters", 0.91, 0.38, 1.34, False, MULTI),
    (None, "1.7B", 0.92, 0.36, 1.62, False, MULTI),
    (None, "4B", 0.67, -0.07, 1.32, False, MULTI),
    (None, "8B (pre-registered test)", 1.20, 0.36, 1.90, True, MULTI),
    ("Study 3 · predicted from a single pass", None, None, None, None, None, None),
    (None, "0.6B", 0.59, 0.20, 0.98, False, ONE),
    (None, "1.7B", 0.68, 0.21, 1.18, False, ONE),
    (None, "4B", 0.60, -0.07, 1.10, False, ONE),
    (None, "8B", -0.15, -0.63, 0.36, False, ONE),
    (None, "All sizes (pre-registered test)", 0.43, 0.13, 0.70, True, ONE),
    ("Study 4 · other model families (EntityQuestions)", None, None, None, None, None, None),
    (None, "Gemma 4 · three sizes (mean)", 1.01, 0.50, 1.61, False, MULTI),
    (None, "OLMo 3 7B", 1.25, 0.69, 2.16, False, MULTI),
    (None, "Both families (pre-registered test)", 1.07, 0.65, 1.62, True, MULTI),
    (None, "Both families, from a single pass", 0.36, 0.13, 0.77, False, ONE),
    ("Study 5 · a second dataset (TriviaQA)", None, None, None, None, None, None),
    (None, "Gemma 4 · three sizes (mean)", 1.68, 0.45, 2.95, False, MULTI),
    (None, "OLMo 3 7B", 2.18, 0.99, 3.50, False, MULTI),
    (None, "Qwen3 · 4B and 8B (mean)", 1.24, -0.14, 2.42, False, MULTI),
    (None, "All six models (pre-registered test)", 1.62, 0.75, 2.46, True, MULTI),
    (None, "All six, from a single pass", 0.28, -0.19, 0.79, False, ONE),
]
INK, INK2, INK3, GRID, BG = "#1F2430", "#4A5160", "#7A8190", "#E6E8EC", "#FFFFFF"
FONT = "Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif"
W, H = 1080, 1350
X0, X1 = 520, 960
VMIN, VMAX = -0.75, 3.75


def X(v):
    return X0 + (v - VMIN) / (VMAX - VMIN) * (X1 - X0)


def t(x, y, s, size=16, w=400, fill=INK, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{w}" fill="{fill}" '
            f'text-anchor="{anchor}">{html.escape(s)}</text>')


p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
     f'<rect width="{W}" height="{H}" fill="{BG}"/>',
     t(60, 84, "Ask five ways. Trust it only", 38, 700),
     t(60, 130, "if the answers agree.", 38, 700),
     t(60, 170, "Extra correct answers at the same low error rate (2–5 % wrong), compared with", 17, 400, INK2),
     t(60, 194, "abstaining on the model's own single-answer confidence.", 17, 400, INK2)]

# legend
lx, ly = 60, 230
for col, name in [(MULTI, "Agreement over 3–5 wordings"), (ONE, "Agreement predicted from one pass")]:
    p.append(f'<circle cx="{lx + 7}" cy="{ly - 5}" r="7" fill="{col}"/>')
    p.append(t(lx + 22, ly, name, 15, 500, INK))
    lx += 22 + len(name) * 8.2 + 34

top, row_h, sec_h = 250, 30, 44
y = top
coords = []
for sec, label, v, lo, hi, emph, col in ROWS:
    if sec:
        y += 14
        p.append(t(60, y + 22, sec, 16.5, 700, INK))
        y += sec_h - 14
        continue
    coords.append((y + row_h / 2, label, v, lo, hi, emph, col))
    y += row_h
plot_top, plot_bot = coords[0][0] - 30, y + 2

for v in [-0.5, 0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
    p.append(f'<line x1="{X(v):.1f}" y1="{plot_top}" x2="{X(v):.1f}" y2="{plot_bot}" '
             f'stroke="{INK3 if v == 0 else GRID}" stroke-width="{1.5 if v == 0 else 1}"/>')
    p.append(t(X(v), plot_bot + 24, f"{v:+.1f}" if v else "0", 13.5, 500, INK3, "middle"))
p.append(t((X0 + X1) / 2, plot_bot + 48, "percentage points of accuracy, with 95 % confidence interval", 13.5, 400, INK3, "middle"))

for cy, label, v, lo, hi, emph, col in coords:
    p.append(t(60, cy + 5.5, label, 16, 700 if emph else 500, INK))
    p.append(f'<line x1="{X(lo):.1f}" y1="{cy}" x2="{X(hi):.1f}" y2="{cy}" stroke="{col}" stroke-width="{4 if emph else 2.5}" '
             f'stroke-linecap="round"><title>{html.escape(label)}: {v:+.2f} [{lo:+.2f}, {hi:+.2f}]</title></line>')
    p.append(f'<circle cx="{X(v):.1f}" cy="{cy}" r="{9.5 if emph else 7.5}" fill="{col}" stroke="{BG}" stroke-width="2"/>')
    p.append(t(X(hi) + 12, cy + 5.5, f"{v:+.1f}", 15, 700 if emph else 500, INK))

y = plot_bot + 92
p.append(f'<line x1="60" y1="{y - 30}" x2="{W - 60}" y2="{y - 30}" stroke="{GRID}"/>')
notes = [("All five pre-registered tests passed:", " agreement adds +1.1 to +1.6 in four model families, two datasets."),
         ("One pass recovers about a third", " of the gain on EntityQuestions; not shown on TriviaQA."),
         ("The price of asking five ways:", " 3–5 model calls per question instead of one.")]
for b, rest in notes:
    p.append(f'<text x="60" y="{y}" font-size="17" fill="{INK}" xml:space="preserve"><tspan font-weight="700">{html.escape(b)}</tspan>'
             f'<tspan font-weight="400"> {html.escape(rest.lstrip())}</tspan></text>')
    y += 29
p.append(t(60, H - 40, "Abstention-trained open models (LoRA), held-out questions never seen in training, ~1,900–2,000 questions per row,", 12.5, 400, INK3))
p.append(t(60, H - 21, "two training seeds. Qwen3-8B and all Study 4–5 models in 4-bit. Small models, one homelab. Work in progress.", 12.5, 400, INK3))
p.append("</svg>")
open("v3_findings.svg", "w", encoding="utf-8").write("\n".join(p))
print("wrote v3_findings.svg")
