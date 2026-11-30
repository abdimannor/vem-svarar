# Vem svarar? (Whose desk is it?)

> **Standalone project, built after the [Building AI](https://buildingai.elementsofai.com/) course.** It is separate from my course submission, [public-decision-risk-lens](https://github.com/abdimannor/public-decision-risk-lens).

## Summary

Many people in Sweden do not know which authority handles their problem: Skatteverket, Försäkringskassan, Migrationsverket, CSN, Arbetsförmedlingen or the municipality. *Vem svarar?* is a small, readable classifier that suggests the right desk for a question written in Swedish, explains why, and **refuses to answer when it is unsure** so that a person takes over.

## Try it

Python 3 and nothing else (tested on 3.9). No packages, no network, no model download.

```
git clone https://github.com/abdimannor/vem-svarar.git
cd vem-svarar
python3 -m vemsvarar ask "Hur ansöker jag om studiemedel för nästa termin?"
python3 -m vemsvarar demo
python3 -m vemsvarar evaluate
python3 -m unittest discover -s tests
```

Real output of `demo` (full text in [docs/demo-output.txt](docs/demo-output.txt)):

```
> Hur ansöker jag om studiemedel för nästa termin?
Troligast: CSN (100%)   [orsak: studiemedel, ansöker, termin]

> Hur ansöker jag om bygglov för en altan?
Troligast: Kommunen (87%)   [orsak: bygglov, ansöker, altan]

> Vad är meningen med livet?
Osäker: jag vill inte gissa. Fråga en människa, till exempel kommunens medborgarservice.
   alternativ: Försäkringskassan 26%, CSN 24%, Arbetsförmedlingen 20%
```

## Background

* Citizens bounce between agencies because responsibility is split by legal category, not by the way people describe their problem ("I am sick and my employer wants a note" involves the employer, a doctor and Försäkringskassan).
* Wrong doors cost time and, for people with little time or money, sometimes the benefit itself.
* My interest is institutional: how an organisation's structure becomes a burden for the person outside it. A small tool that makes the structure legible is a modest answer to that.

## How is it used?

The intended user is a front-desk or call-centre officer, or a municipal service website, who gets a free-text question and wants a first suggestion. The tool is a **triage aid, not a decision-maker**:

1. It returns the most likely authority, the three words that drove the choice, and the runner-up options.
2. Below a confidence threshold it says *Osäker* and does not guess. A human answers.
3. Nothing is stored and nothing leaves the machine.

People affected are the citizens asking, and the officers who must be able to see *why* a suggestion was made. That is why the model is naive Bayes and not a black box: every score can be traced to words.

## Data sources and AI methods

**Data.** 168 questions (28 per authority) in [data/questions.tsv](data/questions.tsv) and 30 held-out questions in [data/heldout.tsv](data/heldout.tsv), all **written by me** in everyday Swedish. They are not real citizens' questions, are not scraped from anywhere, and contain no personal data. This is the biggest limitation, see below.

**Methods**, all implemented from scratch in plain Python following the course chapters:

| Course idea | Used here |
|---|---|
| Naive Bayes classifier (chapter 2) | Multinomial naive Bayes with Laplace smoothing, computed in log space |
| Bag of words and tf-idf (chapter 3) | tf-idf with base-10 logarithm, used by the comparison kNN model |
| Nearest neighbour (chapter 3) | Cosine-similarity kNN as a second opinion |
| Overfitting, training vs test data (chapter 3) | Stratified 5-fold cross-validation, repeated over 5 seeds, plus a held-out set written after the design was fixed |

Two additions beyond the course material that mattered:

* **Character n-grams (3 to 5 letters)** instead of words. Swedish builds long compounds; `studiemedel` and `studielån` share `stud`, `tudi`, `studi`, while whole-word matching sees two unrelated words. Accuracy went from 62% to 76% in cross-validation.
* **Temperature calibration.** Plain naive Bayes is badly overconfident: it said 100% on answers that were wrong, because overlapping n-grams count as independent proof. Dividing the log-scores by a temperature of 10 (chosen by minimising cross-validated log-loss, 2.63 down to 0.76) makes the confidence usable, and only then does *"refuse below 50%"* actually work.

![Results](assets/results.svg)

| Method | Accuracy (5-fold CV, 5 seeds) |
|---|---|
| Always guess the most common authority | 16.7% |
| Naive Bayes, words cut to 6 letters | 61.9% |
| tf-idf kNN, character n-grams | 70.4% |
| **Naive Bayes, character n-grams** | **75.8%** |
| Same model on 30 held-out questions | 86.7% (about ±12 points of uncertainty with so few items) |

With the 0.50 threshold the tool answers 69% of questions and is right on 91% of those (cross-validation, seed 0). Full report: [docs/evaluation.txt](docs/evaluation.txt). Regenerate it with `python3 -m vemsvarar evaluate`.

## Challenges

* **The data is small and synthetic.** 28 questions per authority, all written by one person in one register. The numbers above show that the method works on this kind of text, **not** that it would reach 76% on real citizens' messages, which are longer, messier, in other languages and often about several agencies at once.
* **Known failure.** "Jag blir sjukskriven nästa vecka" goes to Arbetsförmedlingen (65%), probably because `sjukskriven` shares letters with `inskriven` (as in *inskriven som arbetssökande*) in the training text; I have not isolated the cause. The right answer is Försäkringskassan, which comes second at 29%. On the held-out set, sickness-benefit questions were the weakest group.
* **Six categories only.** Real routing has hundreds of desks, and the right answer is often "your employer first" or "your doctor first", which this tool does not model.
* **Fairness.** Language models of this kind work worst for people who write differently from the training data: second-language Swedish, dialect, dictation errors. Any real deployment must be evaluated on such groups separately, and a human route must always remain open. The abstain rule helps but is not enough on its own.
* **Not legal advice.** It routes; it does not say what you are entitled to.

## What next?

* Collect consented, anonymised real questions from a municipal service desk (a data-protection assessment first) and measure again.
* Handle several agencies per question (multi-label) and add "employer", "doctor", "union" as destinations.
* Test a proper Swedish stemmer or word embeddings against character n-grams.
* Add Easy Swedish, English, Arabic and Somali questions and measure the gap.
* A small web front end for the officer, with a one-click "this was wrong" that feeds a review queue.

## Acknowledgments

* The Building AI course by Reaktor Innovations and the University of Helsinki, for the methods (naive Bayes, tf-idf, nearest neighbour, cross-validation).
* The six Swedish authorities (five agencies and the municipality) are real names used only as labels; this project is not affiliated with any of them.
* All questions are original text by the author. No third-party code or data is included.
* License: MIT, see [LICENSE](LICENSE).
