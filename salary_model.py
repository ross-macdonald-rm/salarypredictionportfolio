"""Train a salary model and predict salaries for the test postings.

    python salary_model.py            # compare models, train the best, predict
    python salary_model.py --sample 100000   # quicker comparison on a sample

Expects train_features.csv, train_salaries.csv and test_features.csv in data/.
Writes the model, predictions and summaries to output/.
"""
import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

SEED = 42
TARGET = "salary"
RAW_CATEGORICAL = ["jobType", "degree", "major", "industry"]
CATEGORICAL = ["jobType", "industry", "degree_major"]
NUMERIC = ["yearsExperience", "milesFromMetropolis"]
FEATURES = CATEGORICAL + NUMERIC


def load_training_data(data_dir="data"):
    """Join features to salaries and drop invalid (zero or negative) salaries.

    High salaries are kept: they are mostly genuine senior roles, and removing
    them would bias predictions downwards and flatter the measured error.
    """
    data_dir = Path(data_dir)
    features = pd.read_csv(data_dir / "train_features.csv")
    salaries = pd.read_csv(data_dir / "train_salaries.csv")
    df = features.merge(salaries, on="jobId", how="inner", validate="one_to_one")
    return df[df[TARGET] > 0].reset_index(drop=True)


def load_test_data(data_dir="data"):
    df = pd.read_csv(Path(data_dir) / "test_features.csv")
    if df["jobId"].duplicated().any():
        raise ValueError("test_features.csv contains duplicate jobIds")
    return df


def prepare_features(df):
    """Apply identical feature preparation to training and test postings."""
    # pandas reads the text "NONE" as-is, but guard against genuine blanks.
    text = df[RAW_CATEGORICAL].fillna("NONE")
    out = text[["jobType", "industry"]].copy()
    out["degree_major"] = text["degree"] + "_" + text["major"]
    out[NUMERIC] = df[NUMERIC]
    return out[FEATURES]


class IndustryAverage(RegressorMixin, BaseEstimator):
    """Baseline: predict the average training salary for the job's industry."""

    def fit(self, X, y):
        self.overall_ = float(y.mean())
        self.averages_ = y.groupby(X["industry"]).mean()
        return self

    def predict(self, X):
        return X["industry"].map(self.averages_).fillna(self.overall_).to_numpy()


def build_models():
    def ordinal():
        return make_column_transformer(
            (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
            remainder="passthrough",
        )

    return {
        "Baseline (industry average)": IndustryAverage(),
        "Linear regression": make_pipeline(
            make_column_transformer(
                (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                remainder="passthrough",
            ),
            LinearRegression(),
        ),
        "Random forest": make_pipeline(
            ordinal(),
            RandomForestRegressor(
                n_estimators=60, min_samples_leaf=10, max_samples=0.2,
                n_jobs=-1, random_state=SEED,
            ),
        ),
        "Gradient boosting": make_pipeline(
            ordinal(),
            HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.1,
                categorical_features=list(range(len(CATEGORICAL))),
                random_state=SEED,
            ),
        ),
    }


def compare_models(X, y, models=None, folds=5):
    """Return cross-validated mean squared error per model, best first."""
    cv = KFold(folds, shuffle=True, random_state=SEED)
    rows = []
    for name, model in (models or build_models()).items():
        mse = -cross_val_score(model, X, y, cv=cv, scoring="neg_mean_squared_error")
        rows.append({"model": name, "mse": mse.mean(), "mse_std": mse.std()})
        print(f"{name}: MSE {mse.mean():.1f} (+/- {mse.std():.1f})", flush=True)
    return pd.DataFrame(rows).sort_values("mse").reset_index(drop=True)


def feature_importance(model, X, y, max_rows=50_000):
    """Increase in MSE on held-out rows when each feature is shuffled.

    `model` must not have been trained on X and y.
    """
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=SEED)
        y = y.loc[X.index]
    result = permutation_importance(
        model, X, y, scoring="neg_mean_squared_error", n_repeats=3, random_state=SEED
    )
    return pd.Series(result.importances_mean, index=X.columns, name="mse_increase").sort_values(
        ascending=False
    )


def plot_importance(importance):
    fig, ax = plt.subplots(figsize=(8, 4))
    importance.sort_values().plot.barh(ax=ax)
    ax.set_title("What drives the salary predictions")
    ax.set_xlabel("Increase in mean squared error when the feature is shuffled")
    fig.tight_layout()
    return fig


def predict_salaries(model, test_df):
    return pd.DataFrame(
        {"jobId": test_df["jobId"], TARGET: model.predict(prepare_features(test_df)).round(2)}
    )


def run(data_dir="data", output_dir="output", sample=None):
    """Compare models, train the best on all training data and save everything."""
    output_dir = Path(output_dir)
    train = load_training_data(data_dir)
    test = load_test_data(data_dir)
    X, y = prepare_features(train), train[TARGET]

    X_cv, y_cv = X, y
    if sample and sample < len(X):
        X_cv = X.sample(sample, random_state=SEED)
        y_cv = y.loc[X_cv.index]
    print(f"Comparing models on {len(X_cv):,} postings (5-fold cross-validation)")
    scores = compare_models(X_cv, y_cv)
    best = scores.loc[0, "model"]
    print(f"Best model: {best}")

    # Importance needs rows the model has not seen, so use a separate split.
    X_fit, X_held, y_fit, y_held = train_test_split(X_cv, y_cv, test_size=0.2, random_state=SEED)
    importance = feature_importance(build_models()[best].fit(X_fit, y_fit), X_held, y_held)

    model = build_models()[best].fit(X, y)
    predictions = predict_salaries(model, test)

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "salary_model.joblib")
    predictions.to_csv(output_dir / "test_salaries.csv", index=False)
    scores.to_csv(output_dir / "model_scores.csv", index=False)
    importance.to_csv(output_dir / "feature_importance.csv", index_label="feature")
    fig = plot_importance(importance)
    fig.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close(fig)
    print(f"Saved {len(predictions):,} predictions to {output_dir / 'test_salaries.csv'}")
    return scores, importance, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a salary model and predict test salaries.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--sample", type=int, help="compare models on this many rows only")
    args = parser.parse_args()

    names = ["train_features.csv", "train_salaries.csv", "test_features.csv"]
    missing = [n for n in names if not (Path(args.data_dir) / n).exists()]
    if missing:
        parser.error(
            f"missing from {args.data_dir}/: {', '.join(missing)}. Add the original files, "
            "or run make_synthetic_data.py to try it with made-up data."
        )
    run(args.data_dir, args.output_dir, args.sample)
