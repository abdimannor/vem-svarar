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
