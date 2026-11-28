"""LinkedIn / README chart of v3 Study 6: agreement with and without thinking, by model family.
Numbers copied from logs/study6/STUDY6_RESULT.md (accuracy at 2-5 % error, 993 TriviaQA questions)."""
import html

AGREE, OWN = "#3B6FD9", "#8A909C"
INK, INK2, INK3, GRID, BG = "#1F2430", "#4A5160", "#7A8190", "#E6E8EC", "#FFFFFF"
FONT = "Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif"
W, H = 1080, 1350
X0, X1 = 400, 920
# model: (S1 off, S1 on, S3 off, S3 on)
FAMILIES = [("Qwen3 · thinks itself overconfident", [("Qwen3-1.7B", 6.31, 2.99, 6.31, 12.25),
                                                    ("Qwen3-4B", 10.07, 0.00, 12.19, 22.63)]),
            ("Gemma 4 · thinks itself cautious", [("Gemma 4 E2B", 8.49, 6.78, 17.59, 16.75),
                                                  ("Gemma 4 E4B", 10.57, 10.37, 21.11, 22.59)])]
EFFECTS = [("Qwen3 (mean of two)", 8.19, 5.92, 10.88, False),
           ("Gemma 4 (mean of two)", 0.32, -2.17, 3.66, False),
           ("All four (pre-registered test)", 4.25, 2.49, 6.41, True)]


def t(x, y, s, size=16, w=400, fill=INK, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{w}" fill="{fill}" '
            f'text-anchor="{anchor}">{html.escape(s)}</text>')


p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
     f'<rect width="{W}" height="{H}" fill="{BG}"/>',
     '<defs>' + "".join(f'<marker id="a{n}" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" '
                        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                        for n, c in (("A", AGREE), ("O", OWN))) + '</defs>',
     t(60, 84, "Thinking helps agreement.", 38, 700),
     t(60, 130, "But only for one of two families.", 38, 700),
     t(60, 170, "Share answered correctly at a low error rate (2–5 % wrong), thinking off → on.", 17, 400, INK2),
     t(60, 194, "Base models, 993 fresh trivia questions, each asked five ways. Pre-registered Study 6.", 17, 400, INK2)]

# legend
lx, ly = 60, 236
for col, name in [(AGREE, "Agreement over five wordings"), (OWN, "Model's own confidence, one answer")]:
    p.append(f'<circle cx="{lx + 7}" cy="{ly - 5}" r="7" fill="{col}"/>')
    p.append(t(lx + 22, ly, name, 15, 500, INK))
    lx += 22 + len(name) * 8.2 + 34
p.append(f'<circle cx="{lx + 7}" cy="{ly - 5}" r="6" fill="none" stroke="{INK3}" stroke-width="2"/>')
p.append(t(lx + 20, ly, "off", 15, 500, INK3))
p.append(f'<circle cx="{lx + 62}" cy="{ly - 5}" r="7" fill="{INK3}"/>')
p.append(t(lx + 76, ly, "on", 15, 500, INK3))

# panel 1: levels, arrows from thinking off to thinking on
VMAX1 = 25
X = lambda v: X0 + v / VMAX1 * (X1 - X0)
y, rows = 286, []
for fam, models in FAMILIES:
    y += 40
    p.append(t(60, y, fam, 17, 700, INK))
    y += 18
    for name, s1o, s1n, s3o, s3n in models:
        y += 36
        p.append(t(60, y + 17, name, 16, 600, INK))
        for kind, off, on, col, mk in (("agreement", s3o, s3n, AGREE, "A"), ("own confidence", s1o, s1n, OWN, "O")):
            rows.append(y)
            p.append(t(200, y + 5.5, kind, 14, 400, INK3))
            if abs(on - off) > 2.0:              # short changes: just the two dots
                end = X(on) + (-8 if on > off else 8)
                p.append(f'<line x1="{X(off):.1f}" y1="{y}" x2="{end:.1f}" y2="{y}" stroke="{col}" stroke-width="2.5" marker-end="url(#a{mk})"/>')
            p.append(f'<circle cx="{X(off):.1f}" cy="{y}" r="6.5" fill="{BG}" stroke="{col}" stroke-width="2.5"/>')
            p.append(f'<circle cx="{X(on):.1f}" cy="{y}" r="7.5" fill="{col}" stroke="{BG}" stroke-width="2">'
                     f'<title>{html.escape(name)} {kind}: off {off:.1f}, on {on:.1f}</title></circle>')
            p.append(t(X1 + 22, y + 5.5, f"{off:.1f} → {on:.1f}", 15, 700 if kind == "agreement" else 500,
                       INK if kind == "agreement" else INK3))
            y += 36
top1, bot1 = rows[0] - 22, rows[-1] + 18
for v in range(0, VMAX1 + 1, 5):
    p.insert(6, f'<line x1="{X(v):.1f}" y1="{top1}" x2="{X(v):.1f}" y2="{bot1}" stroke="{INK3 if v == 0 else GRID}" stroke-width="1"/>')
    p.append(t(X(v), bot1 + 22, f"{v} %", 13.5, 500, INK3, "middle"))

# panel 2: thinking's effect on agreement, with 95 % CI
y = bot1 + 92
p.append(f'<line x1="60" y1="{y - 34}" x2="{W - 60}" y2="{y - 34}" stroke="{GRID}"/>')
p.append(t(60, y, "What thinking adds to agreement (percentage points, 95 % CI)", 17, 700, INK))
VMIN2, VMAX2 = -4, 12
X2 = lambda v: X0 + (v - VMIN2) / (VMAX2 - VMIN2) * (X1 - X0)
y += 26
ys = []
for label, v, lo, hi, emph in EFFECTS:
    y += 44
    ys.append(y)
    p.append(t(60, y + 5.5, label, 16, 700 if emph else 500, INK))
    p.append(f'<line x1="{X2(lo):.1f}" y1="{y}" x2="{X2(hi):.1f}" y2="{y}" stroke="{AGREE}" stroke-width="{4 if emph else 2.5}" stroke-linecap="round"/>')
    p.append(f'<circle cx="{X2(v):.1f}" cy="{y}" r="{9.5 if emph else 7.5}" fill="{AGREE}" stroke="{BG}" stroke-width="2">'
             f'<title>{html.escape(label)}: {v:+.2f} [{lo:+.2f}, {hi:+.2f}]</title></circle>')
    p.append(t(X1 + 22, y + 5.5, f"{v:+.2f}", 15, 700 if emph else 500, INK))
top2, bot2 = ys[0] - 22, ys[-1] + 20
for v in range(VMIN2, VMAX2 + 1, 4):
    p.insert(6, f'<line x1="{X2(v):.1f}" y1="{top2}" x2="{X2(v):.1f}" y2="{bot2}" stroke="{INK3 if v == 0 else GRID}" stroke-width="{1.5 if v == 0 else 1}"/>')
    p.append(t(X2(v), bot2 + 22, f"{v:+d}" if v else "0", 13.5, 500, INK3, "middle"))

y = bot2 + 92
p.append(f'<line x1="60" y1="{y - 32}" x2="{W - 60}" y2="{y - 32}" stroke="{GRID}"/>')
notes = [("Qwen3", "gains correct answers when it thinks but loses its own sense of doubt. Agreement gives it back."),
         ("Gemma 4", "becomes more careful when it thinks. Agreement without thinking already does that job."),
         ("The price", "of thinking is 60–100 times the compute per answer.")]
for b, rest in notes:
    p.append(f'<text x="60" y="{y}" font-size="17" fill="{INK}" xml:space="preserve"><tspan font-weight="700">{html.escape(b)}</tspan>'
             f'<tspan font-weight="400"> {html.escape(rest)}</tspan></text>')
    y += 31
p.append(t(60, H - 40, "Qwen3-1.7B (bf16), Qwen3-4B, Gemma 4 E2B and E4B (4-bit), no fine-tuning. TriviaQA reserve, Phi-3.5 paraphrases,", 12.5, 400, INK3))
p.append(t(60, H - 21, "greedy decoding, thinking budget 2,048 tokens. Small models, one homelab. Work in progress.", 12.5, 400, INK3))
p.append("</svg>")
open("study6_thinking.svg", "w", encoding="utf-8").write("\n".join(p))
print("wrote study6_thinking.svg", "panel1", top1, bot1, "panel2", top2, bot2, "notes end", y)
