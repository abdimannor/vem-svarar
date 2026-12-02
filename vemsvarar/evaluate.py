"""Stratified k-fold cross-validation, confusion counts and an abstention curve."""
import random
from collections import Counter, defaultdict


def stratified_folds(labels, k=5, seed=0):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for i, l in enumerate(labels):
        by_class[l].append(i)
    folds = [[] for _ in range(k)]
    for idx in by_class.values():
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return folds


def cross_validate(make_model, texts, labels, k=5, seed=0):
    """Return a list of (true, predicted, confidence, text, p_true) over all held-out items."""
    results = []
    folds = stratified_folds(labels, k, seed)
    for held in folds:
        held_set = set(held)
        train = [i for i in range(len(texts)) if i not in held_set]
        model = make_model().fit([texts[i] for i in train], [labels[i] for i in train])
        for i in held:
            p = model.predict_proba(texts[i])
            pred = max(p, key=p.get)
            results.append((labels[i], pred, p[pred], texts[i], p.get(labels[i], 0.0)))
    return results


def accuracy(results):
    return sum(t == p for t, p, *_ in results) / len(results)


def confusion(results):
    return Counter((t, p) for t, p, *_ in results)


def abstention_curve(results, thresholds=(0.0, 0.5, 0.7, 0.9, 0.99)):
    """For each confidence threshold: share answered, accuracy on those answered."""
    rows = []
    for th in thresholds:
        answered = [r for r in results if r[2] >= th]
        acc = sum(t == p for t, p, *_ in answered) / len(answered) if answered else float("nan")
        rows.append((th, len(answered) / len(results), acc))
    return rows


def log_loss(results):
    """Mean -log(probability given to the true authority). Lower is better calibrated."""
    import math
    return sum(-math.log(max(r[4], 1e-9)) for r in results) / len(results)


def wilson_interval(successes, n, z=1.96):
    """95% Wilson score interval for a proportion; better than +-2SE for small n."""
    if n == 0:
        return (float("nan"), float("nan"))
    import math
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def predict_set(model, texts, labels):
    """Score a fixed model on a test set. Same tuple layout as cross_validate."""
    out = []
    for text, label in zip(texts, labels):
        p = model.predict_proba(text)
        pred = max(p, key=p.get)
        out.append((label, pred, p[pred], text, p.get(label, 0.0)))
    return out


def selective_summary(results, threshold):
    """What the tool does with an abstain rule: coverage, accuracy when answered, errors that reach a person.

    ``wrong_answers`` counts questions the tool answered *and* got wrong: the
    errors nobody is warned about. Abstentions are not errors, they are hand-overs.
    """
    answered = [r for r in results if r[2] >= threshold]
    right = sum(t == p for t, p, *_ in answered)
    return {
        "n": len(results),
        "answered": len(answered),
        "abstained": len(results) - len(answered),
        "right": right,
        "wrong_answers": len(answered) - right,
        "coverage": len(answered) / len(results) if results else float("nan"),
        "accuracy_when_answered": right / len(answered) if answered else float("nan"),
    }


def per_class(results):
    """Precision and recall per authority (no abstention)."""
    classes = sorted({t for t, *_ in results} | {p for _, p, *_ in results})
    rows = []
    for c in classes:
        tp = sum(t == c and p == c for t, p, *_ in results)
        pred = sum(p == c for _, p, *_ in results)
        true = sum(t == c for t, *_ in results)
        rows.append((c, tp / pred if pred else float("nan"), tp / true if true else float("nan"), true))
    return rows
