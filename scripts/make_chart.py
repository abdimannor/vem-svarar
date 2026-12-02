"""Regenerate assets/results.svg from the real cross-validation numbers."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vemsvarar import data
from vemsvarar.__main__ import NGRAMS, best_model
from vemsvarar.evaluate import abstention_curve, accuracy, cross_validate, predict_set
from vemsvarar.models import MajorityBaseline, NaiveBayes, TfidfKNN

T, L = data.load()
models = [
    ("Majority guess", MajorityBaseline),
    ("NB, words", lambda: NaiveBayes()),
    ("kNN, n-grams", lambda: TfidfKNN(k=5, ngrams=NGRAMS)),
    ("NB, n-grams", best_model),
]
accs = [(n, sum(accuracy(cross_validate(m, T, L, seed=s)) for s in range(5)) / 5) for n, m in models]
final = best_model().fit(T, L)
held = [("Held-out A", accuracy(predict_set(final, *data.load(data.HELDOUT_PATH)))),
        ("Held-out B", accuracy(predict_set(final, *data.load(data.HELDOUT_B_PATH))))]
curve = abstention_curve(cross_validate(best_model, T, L), (0.0, 0.3, 0.4, 0.5, 0.7, 0.8, 0.9))

W, H = 760, 450
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif" font-size="12">',
     f'<rect width="{W}" height="{H}" fill="#fbfaf7"/>',
     '<text x="20" y="26" font-size="15" font-weight="bold" fill="#1b2a41">Left: accuracy by method. Right: answer less, be right more.</text>']
# left: bars
for i, (n, a) in enumerate(accs):
    y = 60 + i * 55
    o.append(f'<text x="20" y="{y+16}" fill="#1b2a41">{n}</text>')
    o.append(f'<rect x="130" y="{y}" width="{a*220:.0f}" height="26" fill="#2f6f8f"/>')
    o.append(f'<text x="{130+a*220+6:.0f}" y="{y+17}" fill="#1b2a41">{a:.0%}</text>')
o.append('<text x="20" y="292" font-size="11" fill="#555">NB, n-grams trained on all 168, tested on:</text>')
for i, (n, a) in enumerate(held):
    y = 305 + i * 55
    o.append(f'<text x="20" y="{y+16}" fill="#1b2a41">{n}</text>')
    o.append(f'<rect x="130" y="{y}" width="{a*220:.0f}" height="26" fill="#c2562b"/>')
    o.append(f'<text x="{130+a*220+6:.0f}" y="{y+17}" fill="#1b2a41">{a:.0%}</text>')
# right: line, x = share answered, y = accuracy-when-answered
x0, y0, w, h = 450, 280, 280, 190
o.append(f'<line x1="{x0}" y1="{y0}" x2="{x0+w}" y2="{y0}" stroke="#999"/><line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0-h}" stroke="#999"/>')
o.append(f'<text x="{x0}" y="{y0+22}" fill="#555">share of questions answered (0% to 100%)</text>')
o.append(f'<text x="{x0-6}" y="{y0-h-8}" fill="#555">accuracy when answered (50% to 100%)</text>')
pts = []
for th, cov, acc in curve:
    if acc == acc:
        pts.append((x0 + cov * w, y0 - (acc - 0.5) / 0.5 * h, th))
o.append('<polyline fill="none" stroke="#c2562b" stroke-width="2.5" points="' + " ".join(f"{x:.0f},{y:.0f}" for x, y, _ in pts) + '"/>')
for x, y, th in pts:
    o.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="3.5" fill="#c2562b"/><text x="{x:.0f}" y="{y-8:.0f}" font-size="10" fill="#555" text-anchor="middle">{th:.1f}</text>')
o.append('<text x="20" y="420" font-size="10" fill="#777">Blue: 5-fold cross-validation on 168 questions, mean of 5 seeds. Orange: A = 30 questions by the author, B = 48 by a second writer.</text>')
o.append('<text x="20" y="436" font-size="10" fill="#777">Right: cross-validation, point labels = confidence threshold. No abstention in the bars.</text>')
o.append('</svg>')
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "results.svg")
open(out, "w", encoding="utf-8").write("\n".join(o))
print("wrote", out)
