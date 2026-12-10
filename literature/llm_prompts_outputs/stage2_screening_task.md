## The task

Screen each record by title, venue and abstract for an audit of software-engineering studies of fairness in tabular classifiers.

Include only if ALL hold:
I1 published in ICSE (main track or its companion tracks such as SEIS), FSE (incl. Proceedings of the ACM on Software Engineering), ASE, ISSTA, ESEM, EASE, TSE, TOSEM, EMSE, JSS or IST, 2017-2026. Other conferences whose name only looks similar (SERA, SEKE, ICSES, etc.) fail I1.
I2 a full research paper that is a primary empirical study: it runs its own experiments or measurements.
I3 the system under test is a classifier trained on tabular data. Exclude only if the abstract shows it is NOT (images, text, speech, code, recommender, LLM). If the data type is not stated but the task is a decision about people (credit, hiring, recidivism, insurance, income) choose unsure. 'Deep learning' or 'DNN' alone is no reason to exclude.
I4 fairness means how an ML model treats people with a protected attribute, and the paper reports at least one fairness verdict (a group metric, discriminatory inputs found, or a mitigation result). Fairness of smart contracts, scheduling, resource allocation, or unrelated topics fails I4.

Exclude if any holds:
E1 secondary study (review, survey, mapping, scoping study, research agenda).
E2 a study of people (interviews, practitioner surveys, user studies, experiments with students).
E3 language models, LLMs, NLP, vision, speech or recommender systems, unless the paper also tests a tabular classifier.
E4 short paper (posters, NIER, doctoral symposium, tool demos; 'in this short paper'), or a vision, position or conceptual paper without an evaluation.
E5 a shorter version of another study (only if the abstract says so).
E6 a study of general ML engineering practices (scaling, feature selection, hyperparameters) rather than of a fairness-testing technique, a mitigation method or a benchmark of them.
E7 a general deep-learning method for which fairness is a side application (aimed mainly at robustness or accuracy).

Answer: dec = include, exclude or unsure (unsure goes to full text). crit = the first criterion that fails, in the order I1, I4, E1, E2, E3, E4, E6, E7, I2, I3, E5; 'none' for include or unsure. why = at most 15 words.

## The fields

- "dec": one of "include", "exclude", "unsure"
- "crit": one of "none", "I1", "I2", "I3", "I4", "E1", "E2", "E3", "E4", "E5", "E6", "E7"
- "why": text
- "quote": four to ten words in a row, copied from the item, on which the answer rests; null where it rests on something that the item leaves out
