import unittest

from vemsvarar import data
from vemsvarar.evaluate import cross_validate, stratified_folds
from vemsvarar.models import NaiveBayes, TfidfKNN
from vemsvarar.__main__ import best_model, answer
from vemsvarar.text import tokenize


class TextTests(unittest.TestCase):
    def test_tokenize_lowercases_stems_and_drops_stopwords(self):
        self.assertEqual(tokenize("Hur ansöker jag om Studiemedel?"), ["ansöke", "studie"])

    def test_swedish_letters_survive(self):
        self.assertIn("föräld", tokenize("föräldrapenning"))


class DataTests(unittest.TestCase):
    def test_corpus_is_balanced(self):
        _, labels = data.load()
        counts = {l: labels.count(l) for l in set(labels)}
        self.assertEqual(len(counts), 6)
        self.assertEqual(set(counts.values()), {28})
        self.assertEqual(len(set(counts.values())), 1)

    def test_heldout_b_is_balanced_and_every_label_has_an_official_source(self):
        import csv
        with open(data.HELDOUT_B_PATH, encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        counts = {}
        for r in rows:
            counts[r["authority"]] = counts.get(r["authority"], 0) + 1
            self.assertTrue(r["source"].startswith("https://"), r)
        self.assertEqual(counts, {c: 8 for c in set(data.load()[1])})

    def test_out_of_scope_labels_are_outside_the_six_desks(self):
        _, labels = data.load(data.OUT_OF_SCOPE_PATH)
        self.assertTrue(labels)
        self.assertFalse(set(labels) & set(data.load()[1]))

    def test_no_question_appears_in_two_files(self):
        files = [data.DEFAULT_PATH, data.HELDOUT_PATH, data.HELDOUT_B_PATH, data.OUT_OF_SCOPE_PATH]
        seen = {}
        for path in files:
            for q in data.load(path)[0]:
                key = q.strip().lower()
                self.assertNotIn(key, seen, f"{q!r} is in {seen.get(key)} and {path}")
                seen[key] = path


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts, cls.labels = data.load()

    def test_probabilities_sum_to_one(self):
        m = NaiveBayes().fit(self.texts, self.labels)
        p = m.predict_proba("jag vill ansöka om bostadsbidrag")
        self.assertAlmostEqual(sum(p.values()), 1.0)

    def test_obvious_questions(self):
        m = best_model().fit(self.texts, self.labels)
        self.assertEqual(m.predict("Hur återbetalar jag mitt studielån?"), "CSN")
        self.assertEqual(m.predict("Jag vill överklaga mitt utvisningsbeslut"), "Migrationsverket")

    def test_unknown_words_give_prior_not_crash(self):
        m = NaiveBayes().fit(self.texts, self.labels)
        p = m.predict_proba("xyzzy plugh")
        self.assertAlmostEqual(max(p.values()), 1 / 6, places=6)

    def test_folds_are_a_partition(self):
        folds = stratified_folds(self.labels, 5, 0)
        flat = sorted(i for f in folds for i in f)
        self.assertEqual(flat, list(range(len(self.labels))))

    def test_cross_validation_beats_baseline_by_a_wide_margin(self):
        for make in (best_model, lambda: TfidfKNN(k=5, ngrams=(3, 4, 5))):
            res = cross_validate(make, self.texts, self.labels)
            acc = sum(t == p for t, p, *_ in res) / len(res)
            self.assertGreater(acc, 0.6)  # chance is 1/6 = 0.17

    def test_heldout_questions_are_disjoint_from_training(self):
        held, _ = data.load(data.HELDOUT_PATH)
        self.assertFalse(set(held) & set(self.texts))

    def test_abstains_on_nonsense(self):
        m = best_model().fit(self.texts, self.labels)
        self.assertTrue(answer(m, "xyzzy plugh").startswith("Osäker"))


if __name__ == "__main__":
    unittest.main()
