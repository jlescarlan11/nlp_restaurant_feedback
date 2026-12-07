# Restaurant Feedback Analysis

This CMSC176 project uses TF-IDF and logistic regression to identify aspects and predict their sentiment in English restaurant review sentences. The [project proposal](CMSC176_Restaurant_Feedback_Proposal_MAMS-ACSA.docx) describes the model and evaluation plan. The [poster source](poster/poster.tex) contains the course template and example figures.

## Train on MAMS-ACSA

Place `train.xml`, `val.xml`, and `test.xml` from the [pinned MAMS-ACSA release](https://github.com/siat-nlp/MAMS-for-ABSA/tree/cddcdb0f423b3fdb2c76b70744737abed3a00d17/data/MAMS-ACSA/raw) in `data/raw/mams-acsa/`. The source and generated data stay in the Git-ignored `data/` directory. [Dataset paper](https://aclanthology.org/D19-1654/)

Use Python 3.10 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_mams.py
python -m unittest discover -s tests -v
```

### Run the notebooks in order

1. [Restaurant review preparation](prepare_restaurant_reviews.ipynb) audits the published splits. It rejects missing text, invalid labels, and duplicate sentences or overlap across splits. All rows in the pinned release pass these checks.
2. [Model training and comparison](train_restaurant_feedback_models.ipynb) fits both TF-IDF and logistic regression candidates on the training split and exports their validation predictions and scores. It selects the TF-IDF configuration from the validation scores and refits both models on training plus validation. The test split is reserved for final evaluation.

`python train_mams.py` runs the training workflow from the terminal. Open the notebooks with the training Python environment. Install `ipykernel` there if needed.

- `data/processed/mams-acsa/training_run.json` records data checks, split counts, validation scores, and model paths.
- `data/processed/mams-acsa/validation_unigram.jsonl` and `validation_unigram_bigram.jsonl` contain sentence IDs and predicted pairs for evaluation. Parse the validation XML with `python parse_semeval.py data/raw/mams-acsa/val.xml --mams-split val` to get the matching annotations.
- `data/models/mams_acsa.joblib` contains the selected, refitted model.
