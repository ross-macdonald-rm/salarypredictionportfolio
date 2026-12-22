"""Create MADE-UP data with the same columns as the real files.

Use it only to check that the code runs. The salary formula is invented, so
scores measured on this data say nothing about real performance.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

JOBS = dict(CEO=145, CFO=135, CTO=135, VICE_PRESIDENT=125, MANAGER=115, SENIOR=105, JUNIOR=95, JANITOR=70)
INDUSTRIES = dict(OIL=15, FINANCE=15, WEB=6, HEALTH=0, AUTO=-6, SERVICE=-11, EDUCATION=-16)
DEGREES = dict(NONE=-8, HIGH_SCHOOL=-5, BACHELORS=3, MASTERS=7, DOCTORAL=11)
MAJORS = dict(NONE=0, BIOLOGY=1, LITERATURE=0, CHEMISTRY=2, PHYSICS=3, COMPSCI=4, MATH=5, BUSINESS=6, ENGINEERING=8)


def make_postings(rng, rows, first_id):
    degree = rng.choice(list(DEGREES), rows)
    has_major = ~np.isin(degree, ["NONE", "HIGH_SCHOOL"])
    return pd.DataFrame({
        "jobId": [f"JOB{first_id + i}" for i in range(rows)],
        "companyId": [f"COMP{c}" for c in rng.integers(0, 63, rows)],
        "jobType": rng.choice(list(JOBS), rows),
        "degree": degree,
        "major": np.where(has_major, rng.choice(list(MAJORS), rows), "NONE"),
        "industry": rng.choice(list(INDUSTRIES), rows),
        "yearsExperience": rng.integers(0, 25, rows),
        "milesFromMetropolis": rng.integers(0, 100, rows),
    })


def make_salaries(rng, df):
    level = df["jobType"].map(JOBS) + df["industry"].map(INDUSTRIES)
    level += df["degree"].map(DEGREES) + df["major"].map(MAJORS)
    level += 2 * (df["yearsExperience"] - 12) - 0.4 * (df["milesFromMetropolis"] - 50)
    salary = (level * rng.normal(1, 0.16, len(df))).round().clip(17).astype(int)
    salary.iloc[:5] = 0  # the real data has five invalid zero salaries
    return salary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    names = ["train_features.csv", "train_salaries.csv", "test_features.csv"]
    existing = [n for n in names if (args.data_dir / n).exists()]
    if existing:
        parser.error(f"{args.data_dir} already contains {', '.join(existing)}; not overwriting")

    rng = np.random.default_rng(0)
    train = make_postings(rng, args.rows, 1362684407687)
    test = make_postings(rng, args.rows, 1362684407687 + args.rows)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.data_dir / names[0], index=False)
    pd.DataFrame({"jobId": train["jobId"], "salary": make_salaries(rng, train)}).to_csv(
        args.data_dir / names[1], index=False
    )
    test.to_csv(args.data_dir / names[2], index=False)
    print(f"Wrote {args.rows:,} made-up training and test postings to {args.data_dir}/")
