"""Compare a bounded set of local S6E12 baselines on shared validation folds."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
ROUNDS = (225, 450)
SMOOTHING = 30
DIGIT_COLUMNS = (
    "monthly_income", "salary_hike_pct", "years_at_company", "total_working_years",
    "overtime_hours_per_week", "manager_support_score", "burnout_score",
    "engagement_score", "work_life_balance_score", "last_review_score",
)


def load_data():
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    if set(train["attrition"].unique()) != {"Yes", "No"}:
        raise ValueError("Expected Yes and No attrition labels.")
    ids = train["id"].to_numpy()
    y = train["attrition"].eq("Yes").to_numpy(dtype=np.int8)
    x = train.drop(columns=["id", "attrition"])
    xt = test.drop(columns="id")
    if not x.columns.equals(xt.columns):
        raise ValueError("The train and test feature columns differ.")
    return x, xt, y, ids


def profile_data(x, test, y, ids, threads):
    train_hash = pd.util.hash_pandas_object(x, index=False)
    test_hash = pd.util.hash_pandas_object(test, index=False)
    ks, cat_tv, single_auc = {}, {}, {}
    for column in x:
        train_col = x[column]
        test_col = test[column]
        if pd.api.types.is_numeric_dtype(train_col):
            single_auc[column] = float(roc_auc_score(y, train_col))
            ks[column] = float(ks_2samp(train_col, test_col, method="asymp").statistic)
        else:
            train_freq = train_col.value_counts(normalize=True)
            test_freq = test_col.value_counts(normalize=True)
            cat_tv[column] = float(train_freq.subtract(test_freq, fill_value=0).abs().sum() / 2)

    deciles = pd.qcut(ids, 10, labels=False)
    by_mode = pd.Series(y).groupby(x["work_mode"]).agg(["size", "mean"])
    sample = pd.concat([
        x.sample(n=min(len(x), 120_000), random_state=SEED),
        test.sample(n=min(len(test), 120_000), random_state=SEED),
    ], ignore_index=True)
    origin = np.repeat([0, 1], [min(len(x), 120_000), min(len(test), 120_000)])
    sample = categorical_frame(sample)
    a, b = train_test_split(np.arange(len(sample)), test_size=0.25, stratify=origin, random_state=SEED)
    adversarial = tree(15, 200, threads).fit(sample.iloc[a], origin[a])

    return {
        "train_rows": len(x),
        "test_rows": len(test),
        "features": len(x.columns),
        "positive_count": int(y.sum()),
        "positive_rate": float(y.mean()),
        "train_missing": int(x.isna().sum().sum()),
        "test_missing": int(test.isna().sum().sum()),
        "train_duplicate_features": int(train_hash.duplicated().sum()),
        "test_duplicate_features": int(test_hash.duplicated().sum()),
        "test_rows_matching_train": int(test_hash.isin(train_hash).sum()),
        "id_decile_positive_rates": pd.Series(y).groupby(deciles).mean().to_list(),
        "adversarial_auc": float(roc_auc_score(origin[b], adversarial.predict_proba(sample.iloc[b])[:, 1])),
        "adversarial_eval_rows": len(b),
        "distinct_values": x.nunique().to_dict(),
        "numeric_ks": ks,
        "categorical_total_variation": cat_tv,
        "single_numeric_auc": single_auc,
        "work_mode": by_mode.to_dict("index"),
        "tenure_gt_total_years": int(x["years_at_company"].gt(x["total_working_years"]).sum()),
        "promotion_gap_gt_tenure": int(x["years_since_promotion"].gt(x["years_at_company"]).sum()),
    }


def categorical_frame(x):
    categories = x.select_dtypes(include=["string", "object", "bool"]).columns
    return x.astype(dict.fromkeys(categories, "category"))


def domain_features(x):
    return x.assign(
        income_per_age=x["monthly_income"] / x["age"],
        income_per_job_level=x["monthly_income"] / x["job_level"],
        years_before_company=x["total_working_years"] - x["years_at_company"],
        years_before_promotion=x["years_at_company"] - x["years_since_promotion"],
        prior_companies_per_year=x["num_prior_companies"] / (1 + x["total_working_years"]),
        engagement_minus_burnout=x["engagement_score"] - x["burnout_score"],
        support_times_balance=x["manager_support_score"] * x["work_life_balance_score"],
        burnout_times_overtime=x["burnout_score"] * x["overtime_hours_per_week"],
    )


def encode_keys(frame):
    codes = []
    sizes = []
    for column in frame:
        code, values = pd.factorize(frame[column], use_na_sentinel=False)
        codes.append(code.astype(np.int32))
        sizes.append(len(values))
    return np.column_stack(codes), sizes


def digit_keys(x):
    result = {}
    for column in DIGIT_COLUMNS:
        values = x[column].to_numpy()
        if pd.api.types.is_integer_dtype(x[column]):
            result[f"{column}_last_digit"] = values % 10
            result[f"{column}_last_two_digits"] = values % 100
        else:
            result[f"{column}_decimal_digit"] = np.rint(values * 10).astype(int) % 10
    return pd.DataFrame(result, index=x.index)


def hierarchical_rates(count, positive, prior, hierarchy):
    value_to_mid, mid_to_coarse, smoothing = hierarchy
    coarse_weight, mid_weight, value_weight = smoothing
    mid_count = np.bincount(value_to_mid, weights=count, minlength=len(mid_to_coarse))
    mid_positive = np.bincount(value_to_mid, weights=positive, minlength=len(mid_to_coarse))
    coarse_count = np.bincount(mid_to_coarse, weights=mid_count)
    coarse_positive = np.bincount(mid_to_coarse, weights=mid_positive)
    coarse_prior = (coarse_positive + coarse_weight * prior) / (coarse_count + coarse_weight)
    mid_prior = (mid_positive + mid_weight * coarse_prior[mid_to_coarse]) / (mid_count + mid_weight)
    return (positive + value_weight * mid_prior[value_to_mid]) / (count + value_weight)


def target_rates(codes, sizes, y, train_indices, indices, *, hierarchies=None, smoothing=SMOOTHING):
    train_codes = codes[train_indices]
    apply_codes = codes[indices]
    labels = y[train_indices]
    prior = labels.mean()
    result = np.empty(apply_codes.shape, dtype=np.float32)
    for column, size in enumerate(sizes):
        code = train_codes[:, column]
        count = np.bincount(code, minlength=size)
        positive = np.bincount(code, weights=labels, minlength=size)
        if hierarchies and column in hierarchies:
            rates = hierarchical_rates(count, positive, prior, hierarchies[column])
        else:
            rates = (positive + smoothing * prior) / (count + smoothing)
        result[:, column] = rates[apply_codes[:, column]]
    return result


def cross_fitted_rates(
    codes, sizes, y, train_indices, eval_indices, *, hierarchies=None, smoothing=SMOOTHING, inner_folds=4, seed=SEED,
):
    inner = StratifiedKFold(inner_folds, shuffle=True, random_state=seed)
    train_rates = np.empty((len(train_indices), codes.shape[1]), dtype=np.float32)
    for fit, hold in inner.split(train_indices, y[train_indices]):
        train_rates[hold] = target_rates(
            codes, sizes, y, train_indices[fit], train_indices[hold], hierarchies=hierarchies, smoothing=smoothing,
        )
    eval_rates = target_rates(codes, sizes, y, train_indices, eval_indices, hierarchies=hierarchies, smoothing=smoothing)
    return train_rates, eval_rates


def add_encodings(x, rates, names):
    encodings = pd.DataFrame(rates, index=x.index, columns=names)
    return pd.concat([x, encodings], axis=1)


def tree(leaves, iterations, threads, *, learning_rate=0.05, min_child_samples=100):
    return lgb.LGBMClassifier(
        n_estimators=iterations,
        num_leaves=leaves,
        learning_rate=learning_rate,
        min_child_samples=min_child_samples,
        deterministic=True,
        force_col_wise=True,
        n_jobs=threads,
        random_state=SEED,
        verbosity=-1,
    )


def score_tree(preds, name, x_train, y_train, x_eval, leaves, threads, rounds):
    model = tree(leaves, max(rounds), threads).fit(x_train, y_train)
    for n in rounds:
        preds[f"{name}_{n}"] = model.predict_proba(x_eval, num_iteration=n)[:, 1]


def additive_model(x):
    discrete = x.columns[x.nunique() <= 12].union(x.select_dtypes(include="category").columns)
    continuous = x.columns.difference(discrete)
    features = ColumnTransformer([
        ("splines", SplineTransformer(n_knots=6, knots="uniform", include_bias=False, sparse_output=True),
         continuous.to_list()),
        ("categories", OneHotEncoder(handle_unknown="ignore"), discrete.to_list()),
    ], sparse_threshold=1.0)
    return make_pipeline(features, LogisticRegression(C=1.0, max_iter=300))


def compare_fold(x, domain, encoded, names, y, fold, fit, hold, threads):
    x_train = x.iloc[fit]
    x_eval = x.iloc[hold]
    labels = y[fit]
    preds = {}
    for leaves in (4, 15, 31):
        score_tree(preds, f"lgb{leaves}_raw", x_train, labels, x_eval, leaves, threads, ROUNDS)
    score_tree(preds, "lgb15_domain", domain.iloc[fit], labels, domain.iloc[hold], 15, threads, (450,))

    train_rates, eval_rates = cross_fitted_rates(*encoded, y, fit, hold)
    exact_end = len(x.columns)
    score_tree(
        preds, "lgb15_exact_te", add_encodings(x_train, train_rates[:, :exact_end], names[:exact_end]),
        labels, add_encodings(x_eval, eval_rates[:, :exact_end], names[:exact_end]), 15, threads, (450,),
    )
    score_tree(
        preds, "lgb15_exact_digit_te", add_encodings(x_train, train_rates, names),
        labels, add_encodings(x_eval, eval_rates, names), 15, threads, (450,),
    )
    additive = additive_model(x_train).fit(x_train, labels)
    preds["spline_logistic"] = additive.predict_proba(x_eval)[:, 1]
    preds["equal_blend_lgb15_spline"] = (preds["lgb15_raw_450"] + preds["spline_logistic"]) / 2
    scores = " ".join(f"{name}={roc_auc_score(y[hold], p):.6f}" for name, p in preds.items())
    print(f"fold {fold + 1}: {scores}", flush=True)
    return preds


def save_results(profile, predictions, y, ids, folds):
    (ROOT / "logs/data_profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    np.savez_compressed(ROOT / "artifacts/oof/initial_comparison.npz", id=ids, y=y, fold=folds, **predictions)
    pd.DataFrame({"id": ids, "fold": folds}).to_csv(ROOT / "artifacts/folds/stratified5_seed42.csv", index=False)
    base = "lgb15_raw_450"
    baseline_oof = roc_auc_score(y, predictions[base])
    per_fold = {
        name: [roc_auc_score(y[folds == fold], scores[folds == fold]) for fold in range(5)]
        for name, scores in predictions.items()
    }
    base_folds = np.array(per_fold[base])
    with (ROOT / "logs/initial_experiments.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["model", "pooled_auc", "delta_vs_lgb15_raw_450", "mean_fold_auc",
                         "folds_above_baseline", *[f"fold_{fold}" for fold in range(1, 6)]])
        for name, scores in predictions.items():
            auc = roc_auc_score(y, scores)
            folds_scores = per_fold[name]
            writer.writerow([name, auc, auc - baseline_oof, np.mean(folds_scores),
                             int((np.array(folds_scores) > base_folds).sum()), *folds_scores])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6, help="LightGBM threads per fold")
    parser.add_argument("--jobs", type=int, default=2, help="Simultaneous folds")
    args = parser.parse_args()
    if args.threads < 1 or not 1 <= args.jobs <= 5:
        parser.error("use a positive thread count and between one and five jobs")

    x, xt, y, ids = load_data()
    profile = profile_data(x, xt, y, ids, args.threads)
    print(f"train/test adversarial AUC: {profile['adversarial_auc']:.6f}", flush=True)
    keys = pd.concat([x, digit_keys(x)], axis=1)
    encoded = encode_keys(keys)
    names = [f"te_{col}" for col in keys]
    del keys, xt
    x = categorical_frame(x)
    domain = domain_features(x)

    split = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y))
    folds = np.empty(len(y), dtype=np.int8)
    predictions = {}
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(compare_fold, x, domain, encoded, names, y, fold, fit, hold, args.threads)
                   for fold, (fit, hold) in enumerate(split)]
        for fold, (_, hold) in enumerate(split):
            folds[hold] = fold
            for name, values in futures[fold].result().items():
                predictions.setdefault(name, np.empty(len(y)))[hold] = values

    save_results(profile, predictions, y, ids, folds)


if __name__ == "__main__":
    main()
