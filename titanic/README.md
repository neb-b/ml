# Kaggle Titanic (local dev)

This repo is a small local scaffold for the Kaggle Titanic competition.

## Folder layout

- `data/raw/`: Kaggle CSVs (`train.csv`, `test.csv`, `gender_submission.csv`)
- `src/`: training / feature code
- `submissions/`: generated Kaggle submission files (ignored by git)

## Setup (macOS / Linux)

Create a virtualenv:

```bash
cd /Users/sean/Workspace/ml/titanic
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the baseline training + submission:

```bash
python -m src.train --data-dir data/raw --out submissions/baseline.csv
```

Upload `submissions/baseline.csv` to Kaggle.

## Notes

- If you want notebooks:

```bash
jupyter lab
```

