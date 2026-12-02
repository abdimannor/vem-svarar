# Data

| File | Rows | Written by | Labels | Used for |
|---|---|---|---|---|
| `questions.tsv` | 168 (28 per authority) | the project author | author's judgement | training and cross-validation |
| `heldout.tsv` | 30 (5 per authority) | the project author, after the model was fixed | author's judgement | held-out test A |
| `heldout_b.tsv` | 48 (8 per authority) | a second writer (an AI coding assistant, Claude), in a different style, before the model was run on them | each row links to the authority's own page that says it handles the matter | held-out test B |
| `out_of_scope.tsv` | 17 | same as `heldout_b.tsv` | the authority that really handles it, with a link to its own page | measuring whether the tool abstains on questions that belong to none of its six desks |

All questions are invented. None come from real people and none contain personal data.

Notes on labels in `heldout_b.tsv`:

* "Mitt barn är sjukt och jag studerar med studiemedel, vart anmäler jag vab?" is labelled **CSN**, not Försäkringskassan: Försäkringskassan's vab page says students with study support report vab to CSN.
* "A-kassan sa nej och jag har inga pengar till mat" is labelled **Kommunen**: Arbetsförmedlingen's a-kassa page says that if the a-kassa says no you can contact your municipality for economic support.
* Municipal sources are single municipalities (Solna, Umeå, Malmö, Eslöv) plus Boverket's handbook for the housing-adaptation law. Every municipality has these duties, but details such as e-services differ.
* Sources were read on 2 December 2026. Responsibilities change: from 1 December 2026 Skatteverket tells people to apply for ID cards at Polisen, so an ID-card question is in `out_of_scope.tsv` under Polisen.
