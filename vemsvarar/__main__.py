"""Command line: python -m vemsvarar {ask,evaluate,demo}"""
import argparse
import json
import sys

from . import data
from .evaluate import abstention_curve, accuracy, confusion, cross_validate, log_loss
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


def cmd_evaluate(args):
    texts, labels = data.load()
    held_t, held_l = data.load(data.HELDOUT_PATH)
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

    final = best_model().fit(texts, labels)
    held = [(t, max(p, key=p.get), max(p.values()), q, p[t])
            for q, t in zip(held_t, held_l) for p in [final.predict_proba(q)]]
    print(f"\nHeld-out set ({len(held_t)} questions written after the model was fixed): "
          f"accuracy {accuracy(held):.3f}")

    print("\nCalibration: mean log-loss by temperature (lower = probabilities can be trusted more)")
    for temp in (1, 5, 10, 20):
        r = cross_validate(lambda: NaiveBayes(ngrams=NGRAMS, temperature=temp), texts, labels)
        print(f"  temperature {temp:>2}: {log_loss(r):.3f}")

    res = cross_validate(best_model, texts, labels)
    print("\nChosen model: what happens if it may abstain below a confidence threshold (CV, seed 0)")
    print("threshold  answered  accuracy-when-answered")
    for th, cov, acc in abstention_curve(res, (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
        print(f"{th:9.2f}  {cov:8.0%}  {acc:22.1%}")
    print("\nMost common mix-ups (true -> predicted):")
    wrong = [(k, n) for k, n in confusion(res).items() if k[0] != k[1]]
    for (t, p), n in sorted(wrong, key=lambda x: -x[1])[:5]:
        print(f"  {t} -> {p}: {n}")
    print("\nMisrouted held-out questions:")
    for t, p, conf, q, _ in held:
        if t != p:
            print(f"  [{t} -> {p}, {conf:.0%}] {q}")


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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vemsvarar", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="route one question")
    a.add_argument("question", nargs="*", help="the question; if left out, read one question per line from stdin")
    a.add_argument("--threshold", type=float, default=THRESHOLD)
    a.add_argument("--json", action="store_true", help="print one JSON object per question")
    a.set_defaults(fn=cmd_ask)
    e = sub.add_parser("evaluate", help="cross-validate and print an honest report")
    e.set_defaults(fn=cmd_evaluate)
    d = sub.add_parser("demo", help="run a few example questions")
    d.add_argument("--threshold", type=float, default=THRESHOLD)
    d.set_defaults(fn=cmd_demo)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
