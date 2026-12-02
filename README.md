# Vem svarar? (Whose desk is it?)

Vem svarar? takes a question written in Swedish, such as "Hur ansöker jag om studiemedel för nästa termin?", and suggests which of six desks should answer it: Skatteverket, Försäkringskassan, Migrationsverket, CSN, Arbetsförmedlingen or the municipality. It shows the words that tipped the choice, and when it is unsure it says so and leaves the question to a person.

The classifier is small and readable: naive Bayes on character n-grams, written from scratch in plain Python with no packages and no network. Its evaluation is the more useful part. On questions from a second writer it routes 73% correctly. On questions that belong to none of its six desks it still answers about half the time, and every one of those answers is wrong. It is not ready to run unsupervised, and the [error analysis](#what-goes-wrong-and-why) traces each failure to the words that caused it.

This is a standalone project built after the [Building AI](https://buildingai.elementsofai.com/) course. My course submission is a separate repository, [public-decision-risk-lens](https://github.com/abdimannor/public-decision-risk-lens).

## Try it

Python 3.9 or newer and nothing else (tested locally on 3.9 and 3.15, CI on 3.9, 3.12 and 3.13).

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
make docs          # regenerate docs/*.txt and the chart from the code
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

## The problem

Responsibility in the Swedish state is split by legal category, while people describe their lives. "I am sick and my employer wants a note" involves the employer, a doctor and Försäkringskassan. People who knock on the wrong door lose time, and those with little time or money sometimes lose the benefit itself. My interest is institutional: how an organisation's structure becomes a burden for the person outside it. A tool that makes the structure easier to read is a modest answer to that.

The intended user is a front-desk or call-centre officer, or a municipal service website, with a free-text question and a need for a first suggestion. The tool is a triage aid. It returns the most likely authority, the words that favour it over the runner-up, and the other options with their probabilities. Below a confidence threshold it says *Osäker* and does not guess. Nothing is stored and nothing leaves the machine.

The officer has to be able to see why a suggestion was made, which is why the model is naive Bayes. Every score is a sum of per-word scores and can be traced back to the text.

## How it works

### Data

All questions are invented. None are scraped and none contain personal data. This is the largest limitation; see [Limits](#limits). Details in [data/README.md](data/README.md).

| File | Questions | Written by | Used for |
|---|---|---|---|
| [questions.tsv](data/questions.tsv) | 168, 28 per authority | me | training, cross-validation |
| [heldout.tsv](data/heldout.tsv) | 30, 5 per authority | me, after the model was fixed | test A |
| [heldout_b.tsv](data/heldout_b.tsv) | 48, 8 per authority | a second writer (an AI assistant, in a different style), committed before the model was run on them; each label links to the authority's own page | test B |
| [out_of_scope.tsv](data/out_of_scope.tsv) | 17 | same as B, labelled with the authority that really handles it | does it abstain? |

Test B exists because test A shares its author with the training data. A result on test A cannot separate "learned the authorities" from "learned how I write".

### Methods

Everything is implemented in plain Python, following the course chapters:

| Course idea | Used here |
|---|---|
| Naive Bayes classifier (chapter 2) | Multinomial naive Bayes with Laplace smoothing, computed in log space |
| Bag of words and tf-idf (chapter 3) | tf-idf with base-10 logarithm, used by the comparison kNN model |
| Nearest neighbour (chapter 3) | Cosine-similarity kNN as a second opinion |
| Overfitting, training vs test data (chapter 3) | Stratified 5-fold cross-validation, repeated over 5 seeds, plus held-out sets written after the design was fixed |

Two choices outside the course material made the largest difference.

Character n-grams of 3 to 5 letters replace whole words. Swedish builds long compounds: `studiemedel` and `studielån` share `stud`, `tudi` and `studi`, while whole-word matching sees two unrelated words. Cross-validated accuracy went from 62% to 76%.

Temperature calibration makes the confidence usable. Plain naive Bayes said 100% on answers that were wrong, because overlapping n-grams count as independent evidence. Dividing the log-scores by a temperature of 10, chosen by minimising cross-validated log-loss (2.63 down to 0.76), fixes most of that. Only after this step does a rule like "refuse below 50%" mean anything.

## Results

![Results](assets/results.svg)

| Method | Accuracy (5-fold CV, 5 seeds) |
|---|---|
| Always guess the most common authority | 16.7% |
| Naive Bayes, words cut to 6 letters | 61.9% |
| tf-idf kNN, character n-grams | 70.4% |
| Naive Bayes, character n-grams (chosen) | 75.8% |
| Same model, held-out A (30 questions, same author) | 86.7% (95% CI 70 to 95%) |
| Same model, held-out B (48 questions, second writer) | 72.9% (95% CI 59 to 83%) |

With the abstain rule (threshold 0.50, chosen on cross-validation before the test sets existed):

| Test set | Answered | Right when answered | Wrong answers given | Abstained |
|---|---|---|---|---|
| Cross-validation (168) | 69% | 91.4% | | |
| Held-out A (30) | 28 | 26 (92.9%) | 2 | 2 |
| Held-out B (48) | 35 | 28 (80.0%) | 7 | 13 |
| Out of scope (17), should all abstain | 9 | 0 | 9 | 8 (47%, CI 26 to 69%) |

The column to watch is "wrong answers given": the tool sounds sure, it is wrong, and nobody is warned. Raising the threshold buys fewer of them at the cost of answering less. The sweep in the full report shows that at 0.80 the tool abstains on 82% of out-of-scope questions but answers only 53% of the in-scope ones.

Per authority on test B, recall is lowest for Kommunen (3 of 8) and CSN (5 of 8), and precision is lowest for Försäkringskassan (50%), which collects other desks' questions. The full report, with the threshold sweep, per-authority precision and recall and every misrouted question, is [docs/evaluation.txt](docs/evaluation.txt). CI checks that this file matches what the code prints.

On test B the tf-idf kNN did better than the chosen naive Bayes (79.2% against 72.9%, 38 against 35 of 48). That is three questions with overlapping intervals, so I have not switched models on the strength of a test set. It is a reason to compare them again on real questions.

## What goes wrong and why

Every case below can be checked with `python3 -m vemsvarar evaluate`. Naive Bayes is additive, so each cause can be read off as per-word scores (`NaiveBayes.word_scores`).

A second writer costs 14 points: 86.7% on my own held-out questions, 72.9% on the second writer's. Part of what the model learned is how I phrase things.

It does not know what it does not know. It abstains on only 8 of 17 out-of-scope questions, and some wrong answers are confident. *Körkortstillstånd* goes to Migrationsverket at 98%, because 9 of the 11 training questions containing *tillstånd* belong to Migrationsverket. Parking permits, a municipal matter, go the same way at 83%. Questions about a-kassa go to Arbetsförmedlingen at 78 to 100%; Arbetsförmedlingen's own pages explain the a-kassa, but it is still the wrong desk. A confidence threshold catches questions the model finds hard. It cannot catch questions about desks the model has never seen.

It learns shortcut words from a single class. *Arbetsgivare* appears in Arbetsförmedlingen training questions and never in Försäkringskassan ones, so "sjuk i tre veckor och arbetsgivaren har slutat betala sjuklön", which is clearly sjukpenning from day 15, goes to Arbetsförmedlingen at 94%. *Funktionsnedsättning* appears in only two training questions, for Försäkringskassan and Arbetsförmedlingen, never for Kommunen. A ramp for a disabled child (bostadsanpassningsbidrag, which the municipality decides) therefore goes to Försäkringskassan at 93%.

An old "known failure" turned out to have a different cause. "Jag blir sjukskriven nästa vecka" goes to Arbetsförmedlingen (65%). I used to guess that *sjukskriven* looked like *inskriven*. It does not: *sjukskriven* on its own favours Försäkringskassan (score −6.2 for Arbetsförmedlingen against Försäkringskassan). The question is tipped by generic words, *blir* (+8.1) and *göra* (+5.5), whose letter sequences are more common in Arbetsförmedlingen's training questions (*blir* occurs in one training question, an Arbetsförmedlingen one). The explanation used to list *sjukskriven* as a reason, because it compared the winner with the average of all other desks. It now compares the winner with the runner-up and shows *blir, göra, vecka*, which tells the officer that the suggestion rests on nothing.

Some questions do not fit one box. In test A, "sjuk i två veckor och arbetsgivaren vill ha intyg" is labelled Försäkringskassan, but Försäkringskassan's own page says the employer pays the first 14 days and may want the medical certificate. A student's vab goes to CSN, not Försäkringskassan, as Försäkringskassan's vab page says. Routing needs a "your employer first" answer that this tool does not have.

The right answer changes over time. From 1 December 2026 Skatteverket tells people to apply for ID cards at Polisen. CSN stopped granting körkortslån on 1 January 2024 and now only handles repayments. A router like this needs its labels re-checked against the authorities' pages on a schedule, which is why every label in test B carries its source URL.

## Limits

The data is small and synthetic: 28 training questions per authority, written by one person in one register. The numbers show that the method works on this kind of text. They say nothing about real citizens' messages, which are longer, messier, often in other languages and often about several agencies at once.

There are six categories. Real routing has hundreds of desks, and the right answer is often "your employer first" or "your doctor first".

Classifiers of this kind work worst for people who write differently from the training data: second-language Swedish, dialect, dictation errors. A real deployment would have to be evaluated on such groups separately, and a human route must always remain open. The abstain rule helps but is not enough on its own.

It routes. It does not say what anyone is entitled to, and it is not legal advice.

## What next

- Collect consented, anonymised real questions from a municipal service desk, after a data-protection assessment, and measure again.
- Add an explicit "another authority" class, trained on questions for Polisen, Kronofogden, the regions, the a-kassor and others, instead of relying on low confidence alone. Then write a new out-of-scope test set, since the current one has been looked at.
- Rebalance the training data where test B showed shortcut words (employer, disability, permit) by writing questions where those words belong to other desks.
- Handle several agencies per question (multi-label) and add employer, doctor and union as destinations.
- Test a Swedish stemmer or word embeddings against character n-grams.
- Add questions in Easy Swedish, English, Arabic and Somali and measure the gap.
- Add a "this was wrong" button to the local web page that feeds a review queue.

## Credits and licence

The methods (naive Bayes, tf-idf, nearest neighbour, cross-validation) come from the Building AI course by Reaktor Innovations and the University of Helsinki.

The six authorities are real names used only as labels; this project is not affiliated with any of them.

The training questions and test A are my own text. Test B and the out-of-scope set were written with an AI assistant (Claude) as a deliberately different second writer, and their labels were checked against the authorities' own web pages (links in the files, read 2 December 2026). No third-party code or data is included.

MIT licence, see [LICENSE](LICENSE).
