"""Command line: python -m vemsvarar {ask,evaluate,demo,serve}"""
import argparse
import json
import sys

from . import data
from .evaluate import (abstention_curve, accuracy, confusion, cross_validate, log_loss, per_class,
                       predict_set, selective_summary, wilson_interval)
from .models import MajorityBaseline, NaiveBayes, TfidfKNN
from .router import THRESHOLD, format_decision, route

NGRAMS = (3, 4, 5)
TEMPERATURE = 10  # chosen by minimising cross-validated log-loss, see `evaluate`


def best_model():
    # character n-grams: chosen because they handle Swedish compounds (see README)
    return NaiveBayes(ngrams=NGRAMS, temperature=TEMPERATURE)


def _train():
    texts, labels = data.load()
    return best_model().fit(texts, labels)


def answer(model, question, threshold=THRESHOLD):
    """Text answer for one question (kept for backwards compatibility; see router.route)."""
    return format_decision(route(model, question, threshold))


def cmd_ask(args):
    model = _train()
    if args.question:
        questions = [" ".join(args.question)]
    else:  # one question per line on standard input, e.g. a file of questions
        questions = [line.strip() for line in sys.stdin if line.strip()]
    for q in questions:
        d = route(model, q, args.threshold)
        if args.json:
            print(json.dumps(d.to_dict(), ensure_ascii=False))
        else:
            if len(questions) > 1:
                print(f"> {q}")
            print(format_decision(d))
            if len(questions) > 1:
                print()


def _pct_ci(k, n):
    lo, hi = wilson_interval(k, n)
    return f"{k / n:.1%} ({k}/{n}; 95% CI {lo:.0%}-{hi:.0%})"


def _selective_line(name, res, threshold):
    s = selective_summary(res, threshold)
    acc = s["accuracy_when_answered"]
    return (f"  {name:28s} answered {s['answered']:>2}/{s['n']:<2} ({s['coverage']:.0%})  "
            f"right {s['right']:>2}  wrong answers {s['wrong_answers']:>2}  abstained {s['abstained']:>2}  "
            f"accuracy when answered {acc:.1%}")


def cmd_evaluate(args):
    th = args.threshold
    texts, labels = data.load()
    sets = {
        "held-out A": data.load(data.HELDOUT_PATH),
        "held-out B": data.load(data.HELDOUT_B_PATH),
    }
    oos_t, oos_l = data.load(data.OUT_OF_SCOPE_PATH)

    print(f"{len(texts)} training questions, {len(set(labels))} authorities")
    print("accuracy = 5-fold stratified cross-validation, mean over 5 random seeds\n")
    models = {
        "majority baseline": MajorityBaseline,
        "naive Bayes, words cut to 6 letters": lambda: NaiveBayes(),
        "tf-idf kNN, char 3-5-grams (k=5)": lambda: TfidfKNN(k=5, ngrams=NGRAMS),
        "naive Bayes, char 3-5-grams": best_model,
    }
    for name, make in models.items():
        accs = [accuracy(cross_validate(make, texts, labels, seed=s)) for s in range(5)]
        print(f"{name:38s} {sum(accs) / 5:.3f}  (range {min(accs):.3f}-{max(accs):.3f})")

    print("\nSame models trained on all 168 questions, scored on the held-out sets (no abstention):")
    print(f"{'':38s} {'held-out A':>11s} {'held-out B':>11s}")
    for name, make in models.items():
        m = make().fit(texts, labels)
        row = [accuracy(predict_set(m, *sets[k])) for k in sets]
        print(f"{name:38s} {row[0]:>11.3f} {row[1]:>11.3f}")

    final = best_model().fit(texts, labels)
    held = {k: predict_set(final, *v) for k, v in sets.items()}
    oos = predict_set(final, oos_t, oos_l)  # 'true' label is an authority outside the six
    print("\nChosen model, accuracy without abstention:")
    print(f"  held-out A ({len(held['held-out A'])} questions by the author, written after the model was fixed): "
          + _pct_ci(sum(t == p for t, p, *_ in held["held-out A"]), len(held["held-out A"])))
    print(f"  held-out B ({len(held['held-out B'])} questions by a second writer, labels source-checked): "
          + _pct_ci(sum(t == p for t, p, *_ in held["held-out B"]), len(held["held-out B"])))

    print(f"\nChosen model with the abstain rule (threshold {th:.2f}), as a front desk would see it:")
    for name, res in held.items():
        print(_selective_line(name, res, th))
    print(_selective_line("out of scope (should abstain)", oos, th))
    s = selective_summary(oos, th)
    print(f"  -> abstained on {_pct_ci(s['abstained'], s['n'])} of out-of-scope questions")

    print("\nThreshold sweep on the held-out sets (reported, NOT used to pick the threshold):")
    print("threshold  A+B answered  A+B acc-when-answered  out-of-scope abstained")
    both = held["held-out A"] + held["held-out B"]
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        a, o = selective_summary(both, t), selective_summary(oos, t)
        print(f"{t:9.2f}  {a['coverage']:12.0%}  {a['accuracy_when_answered']:21.1%}  "
              f"{o['abstained'] / o['n']:22.0%}")

    print("\nPer authority on held-out B (no abstention): precision, recall")
    for c, prec, rec, n in per_class(held["held-out B"]):
        print(f"  {c:20s} precision {prec:5.0%}   recall {rec:5.0%}   (n={n})")

    print("\nCalibration: mean log-loss by temperature (lower = probabilities can be trusted more)")
    for temp in (1, 5, 10, 20):
        r = cross_validate(lambda: NaiveBayes(ngrams=NGRAMS, temperature=temp), texts, labels)
        print(f"  temperature {temp:>2}: {log_loss(r):.3f}")

    res = cross_validate(best_model, texts, labels)
    print("\nChosen model: what happens if it may abstain below a confidence threshold (CV, seed 0)")
    print("threshold  answered  accuracy-when-answered")
    for t, cov, acc in abstention_curve(res, (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
        print(f"{t:9.2f}  {cov:8.0%}  {acc:22.1%}")
    print("\nMost common mix-ups in cross-validation (true -> predicted):")
    wrong = [(k, n) for k, n in confusion(res).items() if k[0] != k[1]]
    for (t, p), n in sorted(wrong, key=lambda x: (-x[1], x[0]))[:5]:
        print(f"  {t} -> {p}: {n}")
    for name, rs in held.items():
        print(f"\nMisrouted {name} questions [true -> predicted, confidence; * = answered, not abstained]:")
        for t, p, conf, q, _ in rs:
            if t != p:
                print(f"  {'*' if conf >= th else ' '} [{t} -> {p}, {conf:.0%}] {q}")
    print(f"\nOut-of-scope questions the tool answered anyway (confidence >= {th:.2f}):")
    for t, p, conf, q, _ in oos:
        if conf >= th:
            print(f"  [really {t} -> said {p}, {conf:.0%}] {q}")


DEMO = [
    "Hur ansöker jag om studiemedel för nästa termin?",
    "Min deklaration är fel, kan jag ändra den i efterhand?",
    "Jag fick avslag på mitt uppehållstillstånd och vill överklaga",
    "Var anmäler jag att gatlyset är trasigt utanför mitt hus?",
    "Jag blir sjukskriven nästa vecka, vad ska jag göra?",
    "Hur ansöker jag om bygglov för en altan?",
    "Vad är meningen med livet?",
]


def cmd_demo(args):
    model = _train()
    for q in DEMO:
        print(f"> {q}")
        print(answer(model, q, args.threshold))
        print()


def cmd_serve(args):
    from .web import serve
    serve(_train(), args.host, args.port, args.threshold)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vemsvarar", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="route one question")
    a.add_argument("question", nargs="*", help="the question; if left out, read one question per line from stdin")
    a.add_argument("--threshold", type=float, default=THRESHOLD)
    a.add_argument("--json", action="store_true", help="print one JSON object per question")
    a.set_defaults(fn=cmd_ask)
    e = sub.add_parser("evaluate", help="cross-validate and print an honest report")
    e.add_argument("--threshold", type=float, default=THRESHOLD)
    e.set_defaults(fn=cmd_evaluate)
    d = sub.add_parser("demo", help="run a few example questions")
    d.add_argument("--threshold", type=float, default=THRESHOLD)
    d.set_defaults(fn=cmd_demo)
    w = sub.add_parser("serve", help="start a small local web page (http://127.0.0.1:8000)")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--threshold", type=float, default=THRESHOLD)
    w.set_defaults(fn=cmd_serve)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
