"""The routing decision: answer with an authority, or abstain and hand over to a person.

Kept separate from the models so the rule is easy to read and to test:
the tool answers only when the calibrated probability of its top choice
is at least ``threshold``.
"""
from dataclasses import dataclass, field

THRESHOLD = 0.50  # below this the tool does not answer; a person should decide
ABSTAIN_MESSAGE = "Osäker: jag vill inte gissa. Fråga en människa, till exempel kommunens medborgarservice."


@dataclass
class Decision:
    question: str
    authority: object  # str, or None when the tool abstains
    confidence: float  # probability of the top-ranked authority, also when abstaining
    ranked: list = field(default_factory=list)  # [(authority, probability), ...] best first
    reasons: list = field(default_factory=list)  # words that pushed towards the top choice

    @property
    def abstained(self):
        return self.authority is None

    def to_dict(self):
        return {
            "question": self.question,
            "authority": self.authority,
            "abstained": self.abstained,
            "confidence": round(self.confidence, 4),
            "ranked": [{"authority": a, "probability": round(p, 4)} for a, p in self.ranked],
            "reasons": list(self.reasons),
        }


def route(model, question, threshold=THRESHOLD):
    """Return a Decision for one question."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    probs = model.predict_proba(question)
    ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    best, conf = ranked[0]
    if conf < threshold:
        return Decision(question, None, conf, ranked, [])
    reasons = [w for w, _ in model.explain(question)] if hasattr(model, "explain") else []
    return Decision(question, best, conf, ranked, reasons)


def format_decision(d, alternatives=3):
    """Human-readable two-line answer, as printed by the command line."""
    if d.abstained:
        head = ABSTAIN_MESSAGE
    else:
        head = f"Troligast: {d.authority} ({d.confidence:.0%})   [orsak: {', '.join(d.reasons) or '-'}]"
    alts = ", ".join(f"{a} {p:.0%}" for a, p in d.ranked[:alternatives])
    return f"{head}\n   alternativ: {alts}"
