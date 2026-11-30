import csv
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
DEFAULT_PATH = os.path.join(DATA_DIR, "questions.tsv")
HELDOUT_PATH = os.path.join(DATA_DIR, "heldout.tsv")


def load(path=DEFAULT_PATH):
    """Return (questions, labels) from the TSV corpus."""
    questions, labels = [], []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            labels.append(row["authority"])
            questions.append(row["question"])
    return questions, labels
