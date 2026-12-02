"""Tests for the answer-or-abstain decision, the explanations, the CLI and the evaluation helpers."""
import contextlib
import io
import json
import math
import unittest
from unittest import mock

from vemsvarar import data
from vemsvarar.__main__ import best_model, main
from vemsvarar.evaluate import per_class, predict_set, selective_summary, wilson_interval
from vemsvarar.router import ABSTAIN_MESSAGE, THRESHOLD, format_decision, route

SIX = {"Arbetsförmedlingen", "CSN", "Försäkringskassan", "Kommunen", "Migrationsverket", "Skatteverket"}


class FixedModel:
    """A stand-in model that returns fixed probabilities, to test the rule in isolation."""

    def __init__(self, probs):
        self.probs = probs

    def predict_proba(self, text):
        return dict(self.probs)

    def explain(self, text, top=3):
        return [("ord", 1.0)]


class RouteRuleTests(unittest.TestCase):
    def test_answers_at_exactly_the_threshold(self):
        d = route(FixedModel({"CSN": 0.5, "Kommunen": 0.5}), "q", threshold=0.5)
        self.assertFalse(d.abstained)

    def test_abstains_just_below_the_threshold(self):
        d = route(FixedModel({"CSN": 0.49, "Kommunen": 0.3, "Skatteverket": 0.21}), "q", threshold=0.5)
        self.assertTrue(d.abstained)
        self.assertIsNone(d.authority)
        self.assertEqual(d.reasons, [])
        self.assertAlmostEqual(d.confidence, 0.49)

    def test_ties_are_broken_alphabetically_so_output_is_stable(self):
        d = route(FixedModel({"Kommunen": 0.5, "CSN": 0.5}), "q", threshold=0.0)
        self.assertEqual(d.authority, "CSN")

    def test_threshold_zero_never_abstains_and_one_almost_always_does(self):
        m = FixedModel({"CSN": 0.99, "Kommunen": 0.01})
        self.assertFalse(route(m, "q", threshold=0.0).abstained)
        self.assertTrue(route(m, "q", threshold=1.0).abstained)

    def test_rejects_impossible_thresholds(self):
        for bad in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                route(FixedModel({"CSN": 1.0}), "q", threshold=bad)

    def test_default_threshold_is_the_documented_one(self):
        self.assertEqual(THRESHOLD, 0.50)

    def test_format_shows_abstain_message_but_still_lists_alternatives(self):
        text = format_decision(route(FixedModel({"CSN": 0.4, "Kommunen": 0.35, "Skatteverket": 0.25}), "q"))
        self.assertTrue(text.startswith(ABSTAIN_MESSAGE))
        self.assertIn("CSN 40%", text)


class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = best_model().fit(*data.load())

    def test_decision_is_well_formed_and_json_serialisable(self):
        d = route(self.model, "Hur ansöker jag om studiemedel?")
        payload = json.loads(json.dumps(d.to_dict(), ensure_ascii=False))
        self.assertEqual(payload["authority"], "CSN")
        probs = [r["probability"] for r in payload["ranked"]]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertAlmostEqual(sum(probs), 1.0, places=3)
        self.assertEqual({r["authority"] for r in payload["ranked"]}, SIX)

    def test_reasons_favour_the_winner_over_the_runner_up(self):
        for q in ("Hur ansöker jag om bygglov för en altan?", "Min deklaration är fel, kan jag ändra den?"):
            d = route(self.model, q, threshold=0.0)
            runner_up = d.ranked[1][0]
            scores = dict(self.model.word_scores(q, d.authority, runner_up))
            self.assertTrue(d.reasons)
            for w in d.reasons:
                self.assertGreater(scores[w], 0, f"{w!r} listed as a reason but favours {runner_up}")

    def test_known_failure_is_explained_honestly(self):
        # Documented in the README: this goes to Arbetsförmedlingen although it belongs to
        # Försäkringskassan. 'sjukskriven' itself points to Försäkringskassan, so it must
        # not be shown as a reason; the generic words are what tip it over.
        q = "Jag blir sjukskriven nästa vecka, vad ska jag göra?"
        d = route(self.model, q)
        self.assertEqual(d.authority, "Arbetsförmedlingen")
        self.assertNotIn("sjukskriven", d.reasons)
        scores = dict(self.model.word_scores(q, "Arbetsförmedlingen", "Försäkringskassan"))
        self.assertLess(scores["sjukskriven"], 0)

    def test_held_out_accuracy_does_not_silently_drop(self):
        # Floors a few points below the measured values (A 0.867, B 0.729), so a change
        # that makes the model clearly worse fails here instead of in production.
        for path, floor in ((data.HELDOUT_PATH, 0.80), (data.HELDOUT_B_PATH, 0.65)):
            res = predict_set(self.model, *data.load(path))
            acc = sum(t == p for t, p, *_ in res) / len(res)
            self.assertGreaterEqual(acc, floor, path)


class CommandLineTests(unittest.TestCase):
    def run_cli(self, argv, stdin=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch("sys.stdin", io.StringIO(stdin or "")):
            main(argv)
        return out.getvalue()

    def test_ask_prints_an_answer(self):
        self.assertIn("Troligast: CSN", self.run_cli(["ask", "Hur återbetalar jag mitt studielån?"]))

    def test_ask_json_reads_questions_from_stdin(self):
        out = self.run_cli(["ask", "--json"], stdin="Hur får jag bygglov för en altan?\n\nxyzzy plugh\n")
        rows = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(len(rows), 2)  # blank line skipped
        self.assertEqual(rows[0]["authority"], "Kommunen")
        self.assertTrue(rows[1]["abstained"])

    def test_threshold_flag_changes_the_decision(self):
        q = "Hur får jag bygglov?"  # about 55% Kommunen
        self.assertIn("Troligast", self.run_cli(["ask", q]))
        self.assertIn("Osäker", self.run_cli(["ask", "--threshold", "0.9", q]))


class EvaluationHelperTests(unittest.TestCase):
    def test_wilson_interval_known_value(self):
        lo, hi = wilson_interval(26, 30)
        self.assertAlmostEqual(lo, 0.703, places=3)
        self.assertAlmostEqual(hi, 0.947, places=3)
        self.assertTrue(all(math.isnan(x) for x in wilson_interval(0, 0)))

    def test_selective_summary_counts(self):
        res = [("A", "A", 0.9, "", 0.9), ("A", "B", 0.8, "", 0.1), ("B", "B", 0.3, "", 0.3)]
        s = selective_summary(res, 0.5)
        self.assertEqual((s["answered"], s["right"], s["wrong_answers"], s["abstained"]), (2, 1, 1, 1))
        self.assertAlmostEqual(s["accuracy_when_answered"], 0.5)

    def test_per_class_precision_and_recall(self):
        res = [("A", "A", 1, "", 1), ("A", "B", 1, "", 0), ("B", "B", 1, "", 1)]
        rows = {c: (p, r) for c, p, r, _ in per_class(res)}
        self.assertEqual(rows["A"], (1.0, 0.5))
        self.assertEqual(rows["B"], (0.5, 1.0))


if __name__ == "__main__":
    unittest.main()
