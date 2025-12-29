from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def build_model(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(max_iter=500)

    return Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a baseline Titanic model and write a Kaggle submission CSV.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"), help="Directory containing train.csv and test.csv")
    parser.add_argument("--out", type=Path, default=Path("submissions/baseline.csv"), help="Where to write submission CSV")
    args = parser.parse_args()

    train_path = args.data_dir / "train.csv"
    test_path = args.data_dir / "test.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}. Did you unzip titanic.zip into {args.data_dir}?")
    if not test_path.exists():
        raise FileNotFoundError(f"Missing {test_path}. Did you unzip titanic.zip into {args.data_dir}?")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Kaggle baseline: use a reasonable subset of features with simple preprocessing.
    target = "Survived"
    id_col = "PassengerId"
    drop_cols = {target}
    feature_cols = [c for c in train_df.columns if c not in drop_cols and c != id_col]

    X = train_df[feature_cols].copy()
    y = train_df[target].astype(int).copy()

    # Basic feature selection by dtype.
    numeric_features = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    model = build_model(numeric_features=numeric_features, categorical_features=categorical_features)

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    valid_acc = model.score(X_valid, y_valid)
    print(f"Validation accuracy (holdout): {valid_acc:.4f}")

    # Fit on full data and predict test set for submission.
    model.fit(X, y)
    test_pred = model.predict(test_df[feature_cols])

    submission = pd.DataFrame({id_col: test_df[id_col].astype(int), "Survived": test_pred.astype(int)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.out, index=False)
    print(f"Wrote submission: {args.out} ({len(submission)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


