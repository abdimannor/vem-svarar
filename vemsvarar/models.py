"""Two classifiers written from scratch, following the Building AI course.

* NaiveBayes: multinomial naive Bayes with Laplace smoothing, computed in log space.
* TfidfKNN: tf-idf vectors (base-10 log, as in the course) and cosine similarity.
"""
import math
from collections import Counter, defaultdict

from .text import STOPWORDS, TOKEN, tokenize


class NaiveBayes:
    def __init__(self, stem_len=6, alpha=1.0, ngrams=None, temperature=1.0):
        self.stem_len = stem_len
        self.alpha = alpha
        self.ngrams = ngrams
        # Naive Bayes treats every feature as independent evidence, so it is badly
        # overconfident (many overlapping n-grams count as separate proof).
        # Dividing the log-scores by a temperature > 1 softens the probabilities.
        self.temperature = temperature

    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        self.counts = {c: Counter() for c in self.classes}
        n_docs = Counter(labels)
        self.vocab = set()
        for text, label in zip(texts, labels):
            toks = tokenize(text, self.stem_len, ngrams=self.ngrams)
            self.counts[label].update(toks)
            self.vocab.update(toks)
        self.totals = {c: sum(self.counts[c].values()) for c in self.classes}
        self.log_prior = {c: math.log(n_docs[c] / len(labels)) for c in self.classes}
        return self

    def _log_likelihood(self, token, c):
        v = len(self.vocab)
        return math.log((self.counts[c][token] + self.alpha) / (self.totals[c] + self.alpha * v))

    def predict_proba(self, text):
        # Unknown words are ignored: they carry no information about any class.
        toks = [t for t in tokenize(text, self.stem_len, ngrams=self.ngrams) if t in self.vocab]
        logp = {c: self.log_prior[c] + sum(self._log_likelihood(t, c) for t in toks)
                for c in self.classes}
        m = max(logp.values())
        exp = {c: math.exp((v - m) / self.temperature) for c, v in logp.items()}
        z = sum(exp.values())
        return {c: v / z for c, v in exp.items()}

    def predict(self, text):
        p = self.predict_proba(text)
        return max(p, key=p.get)

    def explain(self, text, top=3):
        """Whole words that pushed hardest towards the predicted class.

        Each word's score is the summed log-likelihood advantage of its features
        over the average of the other classes.
        """
        best = self.predict(text)
        others = [c for c in self.classes if c != best]
        scored = []
        for word in dict.fromkeys(w.lower() for w in TOKEN.findall(text)):
            if word in STOPWORDS:
                continue
            total = 0.0
            for t in tokenize(word, self.stem_len, stopwords=False, ngrams=self.ngrams):
                if t in self.vocab:
                    avg_other = sum(self._log_likelihood(t, c) for c in others) / len(others)
                    total += self._log_likelihood(t, best) - avg_other
            scored.append((total, word))
        scored.sort(reverse=True)
        return [(w, round(s, 1)) for s, w in scored[:top] if s > 0]


class TfidfKNN:
    def __init__(self, stem_len=6, k=3, ngrams=None):
        self.stem_len = stem_len
        self.k = k
        self.ngrams = ngrams

    def _vec(self, text):
        toks = tokenize(text, self.stem_len, ngrams=self.ngrams)
        if not toks:
            return {}
        tf = Counter(toks)
        vec = {t: (n / len(toks)) * math.log(self.n_docs / self.df[t], 10) + 1e-9
               for t, n in tf.items() if t in self.df}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def fit(self, texts, labels):
        self.n_docs = len(texts)
        self.df = Counter()
        for text in texts:
            self.df.update(set(tokenize(text, self.stem_len, ngrams=self.ngrams)))
        self.vectors = [self._vec(t) for t in texts]
        self.labels = list(labels)
        self.classes = sorted(set(labels))
        return self

    def predict_proba(self, text):
        q = self._vec(text)
        sims = sorted(((sum(w * d.get(t, 0.0) for t, w in q.items()), l)
                       for d, l in zip(self.vectors, self.labels)), reverse=True)[: self.k]
        score = defaultdict(float)
        for s, l in sims:
            score[l] += s
        z = sum(score.values())
        if z == 0:
            return {c: 1 / len(self.classes) for c in self.classes}
        return {c: score[c] / z for c in self.classes}

    def predict(self, text):
        p = self.predict_proba(text)
        return max(p, key=p.get)


class MajorityBaseline:
    """What you get by always guessing the most common authority."""

    def fit(self, texts, labels):
        self.label = Counter(labels).most_common(1)[0][0]
        self.classes = sorted(set(labels))
        return self

    def predict(self, text):
        return self.label

    def predict_proba(self, text):
        return {c: 1.0 if c == self.label else 0.0 for c in self.classes}
