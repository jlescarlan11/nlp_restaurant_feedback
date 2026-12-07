# Restaurant Feedback Analysis

This CMSC176 project will use TF-IDF and logistic regression to identify aspects and predict their sentiment in English restaurant review sentences. The [project proposal](CMSC176_Restaurant_Feedback_Proposal_MAMS-ACSA.docx) describes the model, evaluation, and planned Streamlit interface.

## Benchmark

The proposed benchmark is **MAMS-ACSA**, with 3,149 training, 400 validation, and 400 test sentences. It covers eight aspect categories and three sentiment labels. Use the published validation split for feature selection and reserve the test split for final evaluation. [Pinned dataset release](https://github.com/siat-nlp/MAMS-for-ABSA/tree/cddcdb0f423b3fdb2c76b70744737abed3a00d17/data/MAMS-ACSA/raw) · [Dataset paper](https://aclanthology.org/D19-1654/)

Keep source XML and generated datasets under `data/`, which Git ignores.

## Current files

- [Proposal](CMSC176_Restaurant_Feedback_Proposal_MAMS-ACSA.docx) documents the MAMS-ACSA plan.
- [Poster source](poster/poster.tex) contains the course template and example figures.
- [SemEval parser](parse_semeval.py) is an ingestion prototype for the earlier SemEval-2014 trial. MAMS-ACSA ingestion and model training are pending.

## Check the parser

The SemEval prototype uses Python 3.9 or later and requires no third-party packages. It writes one JSON record per sentence. The tests use synthetic data.

```sh
python3 parse_semeval.py tests/fixtures/restaurants.xml
python3 -m unittest discover -s tests -v
```
