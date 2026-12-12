# Restaurant Feedback Analysis

This CMSC176 project uses TF-IDF and logistic regression to identify aspects and predict their sentiment in English restaurant review sentences. The [project proposal](CMSC176_Restaurant_Feedback_Proposal_MAMS-ACSA.docx) describes the model and evaluation plan. The [poster](poster/C%20Escarlan-Va-ay.pdf) is the project report, built from the [poster source](poster/poster.tex).

## Train on MAMS-ACSA

The repository includes the original annotated `train.xml`, `val.xml`, and `test.xml` files in [data/raw/mams-acsa](data/raw/mams-acsa/), so you can run the notebooks after cloning and installing the Python dependencies. The XML files match the pinned MAMS-ACSA release from Jiang et al. (2019) byte for byte. [Upstream release](https://github.com/siat-nlp/MAMS-for-ABSA/tree/cddcdb0f423b3fdb2c76b70744737abed3a00d17/data/MAMS-ACSA/raw) · [Dataset paper](https://aclanthology.org/D19-1654/)

The dataset is distributed with its [upstream Apache 2.0 license](data/raw/mams-acsa/LICENSE). Training generates predictions and models locally under `data/processed/` and `data/models/`.

Use Python 3.11 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_mams.py
python evaluate_mams.py
```

### Run the notebooks in order

1. [Data cleaning](data_cleaning.ipynb) audits the published splits. It rejects missing text, invalid labels, and duplicate sentences or overlap across splits. All rows in the pinned release pass these checks.
2. [Training and fine-tuning](training_and_fine_tuning.ipynb) fits both TF-IDF and logistic regression candidates on the training split and exports their validation predictions and scores. It selects the TF-IDF configuration from the validation scores and refits both models on training plus validation. The test split is reserved for final evaluation.
3. [Results and evaluation](results_and_evaluation.ipynb) scores both refitted models and a constant baseline on the test split. It reports aspect detection, sentiment on annotated aspects, aspect–sentiment pairs, and mixed feedback, each with a 95% bootstrap interval. It also compares the two models, breaks the results down by aspect, and reviews the errors with examples.

`python train_mams.py` runs the training workflow from the terminal, and `python evaluate_mams.py` runs the test evaluation. Open the notebooks with the training Python environment. Install `ipykernel` there if needed.

- `data/processed/mams-acsa/training_run.json` records data checks, split counts, validation scores, and model paths.
- `data/processed/mams-acsa/validation_unigram.jsonl` and `validation_unigram_bigram.jsonl` contain sentence IDs and predicted pairs for evaluation. Parse the validation XML with `python parse_semeval.py data/raw/mams-acsa/val.xml --mams-split val` to get the matching annotations.
- `data/models/mams_acsa.joblib` contains the selected, refitted model.
- `data/processed/mams-acsa/evaluation.json` records every test score with its interval. `test_unigram.jsonl` and `test_unigram_bigram.jsonl` contain the test predictions.
- `poster/figures/` and `poster/results_table.tex` contain the figures and the score table for the poster. The results notebook rewrites them.

## Run the demo

```sh
streamlit run app.py
```

The demo opens in the browser and uses the selected model. If the model has not been trained on this computer yet, the app trains it on the first start.

- **One review** splits a review into sentences and marks the aspects in each sentence with their sentiment. A dashed outline marks a label the model is unsure about.
- **Many reviews** reads a CSV file with one review per row, tallies the labels by aspect, and lets you filter and download them. It starts with the [sample reviews](demo/sample_reviews.csv). It reads the first 2,000 rows of a file of up to 20 MB and stops at 20,000 sentences.
- **How reliable is it?** shows the test scores and compares the model with the annotations one test sentence at a time.

The first time Streamlit runs on a computer, it may ask for an email address in the terminal. Press Enter to skip it.

## Build the poster

The poster uses the course template in [poster](poster/) and compiles with LuaLaTeX. On Overleaf, upload the `poster` folder as a project and set the compiler to LuaLaTeX in the project settings.

- The results notebook writes the result figures and `poster/results_table.tex`.
- `python evaluation_figures.py` redraws the pipeline diagram in `poster/figures/pipeline.pdf`.
- `poster/figures/demo.png` is a screenshot of the demo app.
