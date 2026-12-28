"""Reproduce the results from the feature table and the two salience CSV files in data/.

Run with Python, numpy 2.2.6, pandas 2.2.3, scipy 1.15.3 and scikit-learn 1.6.1.
Records go to outputs/. The input row and column order matters
for the seeded development split and MLP initialization, respectively.
"""
from pathlib import Path

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import kendalltau
from sklearn.linear_model import LassoLars
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SEED = 42
ARCHITECTURES = [(width,) * depth for depth in (1, 2, 3) for width in (32, 64, 128)]
ARCHITECTURES += [(80, 80), (90, 90, 90), (95, 110, 120, 120)]
CENTRALITIES = [
    "eigenvector", "pagerank", "hub", "authority", "katz", "out_degree",
    "in_degree", "degree", "relative_in_degree", "closeness", "betweenness",
    "harmonic", "disruption",
]


def read_data():
    def read(name):
        df = pd.read_csv(ROOT / "data" / name, index_col="id", float_precision="round_trip")
        assert df.index.is_unique and not df.index.hasnans
        return df

    features = read("model_features.csv")
    assert len(features) == 2500
    samples = []
    for split, size in [("dev", 2000), ("test", 500)]:
        scores = read(f"salience_1_to_6_{split}.csv")
        frame = features[features.split == split].drop(columns="split")
        assert len(frame) == size and frame.index.equals(scores.index)
        ratings = scores.drop(columns=["n_models", "score"])
        assert ratings.shape[1] == 4 and (scores.n_models == 4).all()
        assert ((ratings >= 1) & (ratings <= 6)).all().all()
        np.testing.assert_allclose(scores.score, ratings.mean(axis=1), atol=1e-12, rtol=0)
        np.testing.assert_array_equal(frame.score, scores.score)
        assert (frame.in_degree + frame.out_degree == frame.degree).all()
        assert (frame.other_citations == (frame.number_of_citations > 0)).all()
        samples.append(frame)
    dev, test = samples
    assert all(np.isfinite(frame).all().all() for frame in samples)
    return dev, test


def configurations(dev):
    pair = ["pagerank", "degree"]
    words = pair + ["word_count"]
    lexical = ["gulpease", "sentences", "flesch", "av_word", "chars", "density"]
    inputs = {"centralities": CENTRALITIES, "pair": pair, "words": words}
    for feature in lexical:
        inputs[feature] = words + [feature]
    for feature in ["distance_in_days", "number_of_citations"]:
        inputs[feature] = words + ["density", feature]

    categories = list(dev.filter(regex="^(law_type_|department_)"))
    assert len(categories) == 27
    base = words + categories
    density = base + ["density"]
    indicator = density + ["other_citations"]
    inputs.update(base=base, act_density=density, indicator=indicator,
                  count=indicator + ["number_of_citations"])
    return {f"{family}_{key}": cols for family in ("lasso", "mlp")
            for key, cols in inputs.items()}


def tau(y, pred):
    return kendalltau(y, pred, variant="b").statistic


def evaluate(y, pred):
    return dict(mae=mean_absolute_error(y, pred), tau=tau(y, pred),
                at_min=(pred == 1).sum(), at_max=(pred == 6).sum())


def fit(train, columns, widths, seed):
    # Keep the original feature file order within each subset.
    cols = [c for c in train if c in columns]
    assert len(cols) == len(columns)
    scaler = RobustScaler()
    x = scaler.fit_transform(train[cols])
    if widths:
        reg = MLPRegressor(hidden_layer_sizes=widths, activation="relu", solver="adam",
                           shuffle=True, early_stopping=True, max_iter=18000, random_state=seed)
    else:
        reg = LassoLars(alpha=0.1, max_iter=1000)
    reg.fit(x, train.score)

    def predict(frame):
        values = reg.predict(scaler.transform(frame[cols]))
        return values.clip(1, 6) if widths else values

    return predict


def acts(frame):
    return frame.index.str.split("#").str[0]


def bootstrap(predictions, baseline, selected):
    """Resample entire acts together, keeping all rankings paired."""
    codes, ids = pd.factorize(acts(predictions))
    matched_lasso = selected.replace("mlp_", "lasso_", 1)
    values = predictions[["score", selected, baseline, "mlp_pair", "lasso_pair", matched_lasso]].to_numpy()
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(10_000):
        counts = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
        y, model, degree, network, linear, matched = np.repeat(values, counts[codes], axis=0).T
        agreement = tau(y, model)
        draws.append((agreement, agreement - tau(y, degree), tau(y, network) - tau(y, linear),
                      agreement - tau(y, matched)))
    intervals = pd.DataFrame(draws, columns=["selected", "selected_minus_baseline",
                                             "mlp_minus_lasso_pair", "selected_minus_matched_lasso"]).quantile([0.025, 0.975])
    intervals.to_csv(OUT / "bootstrap.csv", index_label="quantile")
    print(intervals)


def develop(name, columns, train, val):
    """Select widths on validation at seed 42. Repeat only the chosen widths."""
    def trial(widths, seed):
        predict = fit(train, columns, widths, seed)
        row = dict(model=name, widths="x".join(map(str, widths)), seed=seed)
        predictions = {}
        for label, frame in [("train", train), ("validation", val)]:
            pred = predict(frame)
            predictions[label] = pred
            row.update({f"{label}_{k}": v for k, v in evaluate(frame.score, pred).items()})
        return row, predict, predictions

    with threadpool_limits(limits=1):
        widths_grid = ARCHITECTURES if name.startswith("mlp_") else [()]
        candidates = [trial(widths, SEED) for widths in widths_grid]
        grid = pd.DataFrame([row for row, _, _ in candidates])
        # Ignore undefined correlations from constant predictions.
        choice = grid.validation_tau.idxmax()
        grid["selected"] = grid.index == choice
        widths = widths_grid[choice]
        best, predict, predictions = candidates[choice]
        rows = [best]
        records = {f"{name}_{SEED}": predictions}
        if widths:
            for seed in range(SEED + 1, SEED + 5):
                row, _, predictions = trial(widths, seed)
                rows.append(row)
                records[f"{name}_{seed}"] = predictions
        return grid, rows, records, predict


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    dev, test = read_data()
    train, val = train_test_split(dev, test_size=0.2, random_state=SEED)
    assert (len(train), len(val)) == (1600, 400)
    records = {k: v[["score"]].copy() for k, v in [("train", train), ("validation", val)]}
    specs = configurations(dev)
    pd.DataFrame([dict(model=name, features=",".join(c for c in dev if c in cols))
                  for name, cols in specs.items()]).to_csv(OUT / "inputs.csv", index=False)
    runs = Parallel(n_jobs=int(os.getenv("JOBS", "4")), verbose=5)(
        delayed(develop)(name, cols, train, val) for name, cols in specs.items())
    grids, metrics, fitted = [], [], {}
    for name, (grid, rows, predictions, predict) in zip(specs, runs):
        grids.append(grid)
        metrics.extend(rows)
        fitted[name] = predict
        for key, pred in predictions.items():
            for sample, values in pred.items():
                records[sample][key] = values
    grid = pd.concat(grids, ignore_index=True)
    grid[grid.model.str.startswith("mlp_")].to_csv(OUT / "mlp_search.csv", index=False)
    results = pd.DataFrame(metrics)
    results.to_csv(OUT / "development.csv", index=False)
    pd.concat(records, names=["sample", "id"]).to_csv(OUT / "development_predictions.csv")
    print(results[results.seed == SEED].to_string(index=False))

    primary = results[results.seed == SEED].set_index("model")
    lasso = primary.filter(regex="^lasso_", axis=0)
    mlp = primary.filter(regex="^mlp_", axis=0)
    central = pd.DataFrame(index=CENTRALITIES)
    for label, frame in [("development", dev), ("validation", val)]:
        central[label] = [tau(frame.score, frame[c]) for c in CENTRALITIES]
    baseline = central.validation.idxmax()
    best_lasso = lasso.validation_tau.idxmax()
    best_mlp = mlp.validation_tau.idxmax()
    print("Validation choices:", baseline, best_lasso, best_mlp)
    pd.Series(dict(centrality=baseline, lasso=best_lasso, mlp=best_mlp),
              name="model").to_csv(OUT / "selection.csv", index_label="family")

    # Freeze all fitted models before inspecting test performance.
    central["test"] = [tau(test.score, test[c]) for c in CENTRALITIES]
    central.to_csv(OUT / "centralities.csv", index_label="measure")
    print(central)
    predictions = test[["score", baseline]].copy()
    predictions["act_in_dev"] = acts(test).isin(acts(dev))
    for name, predict in fitted.items():
        predictions[name] = predict(test)
    predictions.to_csv(OUT / "test_predictions.csv")
    test_rows = []
    for label, sample in [("all", predictions), ("unseen", predictions[~predictions.act_in_dev]),
                          ("seen", predictions[predictions.act_in_dev])]:
        for name in predictions.drop(columns=["score", "act_in_dev"]):
            stats = ({"tau": tau(sample.score, sample[name])} if name == baseline
                     else evaluate(sample.score, sample[name]))
            test_rows.append(dict(sample=label, n=len(sample), model=name, **stats))
    test_results = pd.DataFrame(test_rows)
    test_results.to_csv(OUT / "test.csv", index=False)
    print(test_results.to_string(index=False))
    for frame in [train, val, test]:
        print("n, acts, mean score, cited, degree 1:", len(frame), acts(frame).nunique(),
              frame.score.mean(), frame.other_citations.sum(), (frame.degree == 1).sum())
    print("Act IDs absent from development:", acts(predictions[~predictions.act_in_dev]).nunique())
    tied = predictions[test.degree == 1]
    print("Degree 1 test scores and selected MLP agreement:", tied.score.min(), tied.score.max(),
          tau(tied.score, tied[best_mlp]))
    example = records["validation"].loc[["1990|241#7", "1990|241#21"]]
    print(example[["score", "lasso_pair_42", "lasso_density_42"]])
    print("Validation predictions above 6:", (records["validation"].lasso_number_of_citations_42 > 6).sum())
    bootstrap(predictions, baseline, best_mlp)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
