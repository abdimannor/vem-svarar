"""Tokenising and a deliberately crude stemmer for Swedish.

Swedish is highly inflected and compounds words ("studiemedel", "föräldrapenning").
A real stemmer (Snowball) would do better, but a fixed-length prefix keeps the
project dependency-free and easy to inspect. ``stem_len`` is evaluated, not assumed.
"""
import re

TOKEN = re.compile(r"[a-zåäöéü]+", re.IGNORECASE)

# Very frequent function words that carry no routing signal.
STOPWORDS = frozenset(
    """jag mig min mitt mina du ni vi och att det den de en ett som på av för till
    med om hur vad när var vem vilka vilken är har kan ska vill får måste finns
    går inte eller men så efter från vid hos ut in upp ner också bara här där
    sig sin sitt sina era ert ditt din dina man""".split()
)


def char_ngrams(word, sizes):
    """Character n-grams of a word padded with boundary marks: 'lån' -> '<lå', 'lån', 'ån>', ..."""
    padded = f"<{word}>"
    grams = []
    for n in sizes:
        grams.extend(padded[i:i + n] for i in range(len(padded) - n + 1))
    return grams


def tokenize(text, stem_len=6, stopwords=True, ngrams=None):
    """Words -> features.

    ``stem_len``: cut every word to its first N letters (0 = keep whole word).
    ``ngrams``: e.g. (3, 4, 5) to use character n-grams instead. This lets
    compounds share features: 'studiemedel' and 'studielån' both contain '<stu', 'studi'.
    """
    tokens = [t.lower() for t in TOKEN.findall(text)]
    if stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if ngrams:
        return [g for t in tokens for g in char_ngrams(t, ngrams)]
    if stem_len:
        tokens = [t[:stem_len] for t in tokens]
    return tokens
