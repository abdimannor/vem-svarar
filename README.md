# Vem svarar? (Whose desk is it?)

> **Standalone project, built after the [Building AI](https://buildingai.elementsofai.com/) course.** It is separate from my course submission, [public-decision-risk-lens](https://github.com/abdimannor/public-decision-risk-lens).

## Summary

Many people in Sweden do not know which authority handles their problem: Skatteverket, Försäkringskassan, Migrationsverket, CSN, Arbetsförmedlingen or the municipality. *Vem svarar?* is a small, readable classifier that suggests the right desk for a question written in Swedish, explains why, and **refuses to answer when it is unsure** so that a person takes over.

**Measured, in short.** On 48 test questions written by a second writer, with every label checked against the authority's own website, it routes 73% correctly (95% CI 59 to 83%). With the abstain rule it answers 73% of them and is right on 80% of those. On 17 questions that belong to *other* authorities (Polisen, Kronofogden, the region and so on) it abstains on only 8. **So it is not ready to use unsupervised.** The [error analysis](#what-goes-wrong-and-why) shows why.

## Try it

Python 3.9 or newer and nothing else (tested locally on 3.9 and 3.15, CI on 3.9, 3.12 and 3.13). No packages, no network, no model download.

```
git clone https://github.com/abdimannor/vem-svarar.git
cd vem-svarar
make demo          # or: python3 -m vemsvarar demo
```

Other commands (each also works without `make`, see the [Makefile](Makefile)):

```
python3 -m vemsvarar ask "Hur ansöker jag om studiemedel för nästa termin?"
python3 -m vemsvarar ask --json "Hur får jag bygglov?"     # machine-readable
python3 -m vemsvarar ask < questions.txt                  # one question per line
python3 -m vemsvarar serve                                # local web page, http://127.0.0.1:8000
make evaluate      # full evaluation report, the source of every number below
make test          # 36 unit tests
```

The web page runs only on your own machine, stores nothing and logs no questions.

Real output of `demo` (full text in [docs/demo-output.txt](docs/demo-output.txt)):

```
> Hur ansöker jag om studiemedel för nästa termin?
Troligast: CSN (100%)   [orsak: studiemedel, termin, nästa]

> Hur ansöker jag om bygglov för en altan?
Troligast: Kommunen (87%)   [orsak: bygglov, altan, ansöker]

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

1. It returns the most likely authority, the words that favour it *over the runner-up*, and the other options with their probabilities.
2. Below a confidence threshold it says *Osäker* and does not guess. A human answers.
3. Nothing is stored and nothing leaves the machine.

People affected are the citizens asking, and the officers who must be able to see *why* a suggestion was made. That is why the model is naive Bayes and not a black box: every score can be traced to words.

## Data sources and AI methods

**Data** (details in [data/README.md](data/README.md)). All questions are invented, none are scraped and none contain personal data. This is the biggest limitation, see below.

| File | Questions | Written by | Used for |
|---|---|---|---|
| [questions.tsv](data/questions.tsv) | 168, 28 per authority | me | training, cross-validation |
| [heldout.tsv](data/heldout.tsv) | 30, 5 per authority | me, after the model was fixed | test A |
| [heldout_b.tsv](data/heldout_b.tsv) | 48, 8 per authority | a second writer (an AI assistant, in a different style), committed before the model was run on them; **each label links to the authority's own page** | test B |
| [out_of_scope.tsv](data/out_of_scope.tsv) | 17 | same as B, labelled with the authority that really handles it | does it abstain? |

Test B exists because test A shares its author with the training data, so it cannot show whether the model learned the authorities or just my way of writing.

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
| Same model, held-out A (30 questions, same author) | 86.7% (95% CI 70 to 95%) |
| Same model, held-out B (48 questions, second writer) | **72.9%** (95% CI 59 to 83%) |

With the abstain rule (threshold 0.50, chosen on cross-validation before the test sets existed):

| Test set | Answered | Right when answered | Wrong answers given | Abstained |
|---|---|---|---|---|
| Cross-validation (168) | 69% | 91.4% | | |
| Held-out A (30) | 28 | 26 (92.9%) | 2 | 2 |
| Held-out B (48) | 35 | 28 (80.0%) | 7 | 13 |
| Out of scope (17), should all abstain | 9 | 0 | 9 | **8 (47%, CI 26 to 69%)** |

"Wrong answers given" are the errors that matter most: the tool sounds sure and is wrong, and nobody is warned. Full report, including a threshold sweep, per-authority precision and recall and every misrouted question: [docs/evaluation.txt](docs/evaluation.txt). CI checks that this file matches what the code prints.

On test B the tf-idf kNN did better than the chosen naive Bayes (79.2% against 72.9%, 38 against 35 of 48). That is three questions with overlapping intervals, so I have not switched models on the strength of a test set; it is a reason to compare them again on real questions.

## What goes wrong and why

Every case below can be checked with `python3 -m vemsvarar evaluate`. Naive Bayes is additive, so each cause can be read off as per-word scores (`NaiveBayes.word_scores`).

* **A second writer costs 14 points.** 86.7% on my own held-out questions, 72.9% on the second writer's. Part of what the model learned is how I phrase things.
* **It does not know what it does not know.** It abstains on only 8 of 17 out-of-scope questions, and some wrong answers are confident: *körkortstillstånd* goes to Migrationsverket at 98%, because 9 of the 11 training questions containing *tillstånd* belong to Migrationsverket. Parking permits (a municipal matter) go the same way at 83%. Questions about a-kassa go to Arbetsförmedlingen at 78 to 100%. That is understandable, since Arbetsförmedlingen's own pages explain the a-kassa, but it is still the wrong desk. A confidence threshold can only catch questions the model finds *hard*, not questions about desks it has never seen.
* **Shortcut words learned from one class.** *Arbetsgivare* appears in Arbetsförmedlingen training questions and never in Försäkringskassan ones. So "sjuk i tre veckor och arbetsgivaren har slutat betala sjuklön", which is clearly sjukpenning from day 15, goes to Arbetsförmedlingen at 94%. *Funktionsnedsättning* appears in only two training questions, for Försäkringskassan and Arbetsförmedlingen, never for Kommunen. So a ramp for a disabled child (bostadsanpassningsbidrag, which the municipality decides) goes to Försäkringskassan at 93%. Kommunen has the lowest recall on test B (3 of 8).
* **The old "known failure", now explained.** "Jag blir sjukskriven nästa vecka" goes to Arbetsförmedlingen (65%). I used to guess that *sjukskriven* looked like *inskriven*. That was wrong. *Sjukskriven* on its own favours Försäkringskassan (score −6.2 for Arbetsförmedlingen against Försäkringskassan). The question is tipped by generic words, *blir* (+8.1) and *göra* (+5.5), whose letter sequences are more common in Arbetsförmedlingen's training questions (*blir* occurs in one training question, an Arbetsförmedlingen one). The explanation used to list *sjukskriven* as a reason, because it compared the winner with the average of all other desks. It now compares the winner with the runner-up and shows *blir, göra, vecka*. That is an honest signal to the officer that the suggestion rests on nothing.
* **Labels are less clear-cut than six boxes.** In test A, "sjuk i två veckor och arbetsgivaren vill ha intyg" is labelled Försäkringskassan, but Försäkringskassan's own page says the employer pays the first 14 days and may want the medical certificate. A student's vab goes to CSN, not Försäkringskassan (Försäkringskassan's vab page says so). Routing needs a "your employer first" answer that this tool does not have.
* **The right answer changes over time.** From 1 December 2026 Skatteverket tells people to apply for ID cards at Polisen. CSN stopped granting körkortslån on 1 January 2024 and now only handles repayments. A router like this needs its labels re-checked against the authorities' pages on a schedule, and every label in test B carries its source URL for that reason.

## Challenges

* **The data is small and synthetic.** 28 questions per authority for training, written by one person in one register. The numbers above show that the method works on this kind of text, **not** what it would reach on real citizens' messages, which are longer, messier, in other languages and often about several agencies at once.
* **Six categories only.** Real routing has hundreds of desks, and the right answer is often "your employer first" or "your doctor first", which this tool does not model.
* **Fairness.** Language models of this kind work worst for people who write differently from the training data: second-language Swedish, dialect, dictation errors. Any real deployment must be evaluated on such groups separately, and a human route must always remain open. The abstain rule helps but is not enough on its own.
* **Not legal advice.** It routes; it does not say what you are entitled to.

## What next?

* Collect consented, anonymised real questions from a municipal service desk (a data-protection assessment first) and measure again.
* Add an explicit "another authority" class, trained on questions for Polisen, Kronofogden, the regions, a-kassorna and others, instead of relying on low confidence alone. Then write a **new** out-of-scope test set, since the current one has now been looked at.
* Rebalance the training data where test B showed shortcut words (employer, disability, permit) by writing questions where those words belong to other desks.
* Handle several agencies per question (multi-label) and add "employer", "doctor", "union" as destinations.
* Test a proper Swedish stemmer or word embeddings against character n-grams.
* Add Easy Swedish, English, Arabic and Somali questions and measure the gap.
* Add a one-click "this was wrong" to the local web page that feeds a review queue.

## Acknowledgments

* The Building AI course by Reaktor Innovations and the University of Helsinki, for the methods (naive Bayes, tf-idf, nearest neighbour, cross-validation).
* The six Swedish authorities (five agencies and the municipality) are real names used only as labels; this project is not affiliated with any of them.
* Training questions and test A are original text by the author. Test B and the out-of-scope set were written with an AI assistant (Claude) as a deliberately different second writer; their labels were checked against the authorities' own web pages (links in the files, read 2 December 2026). No third-party code or data is included.
* License: MIT, see [LICENSE](LICENSE).
