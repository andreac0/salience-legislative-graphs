"""Verify the LLM ensemble and measure agreement using the bundled data."""
from itertools import combinations
from math import fsum

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from run_results import OUT, ROOT, SEED, tau

DATA = ROOT / "data"
MODELS = ["GPT-4.1-mini", "GPT-5.4-mini", "Mistral-Large-3", "Kimi-K2.6"]


def expert_scores(ratings):
    """Shift the ten raw criterion ratings to 1–6 before taking a harmonic mean."""
    if ratings.shape[1] != 10 or not ratings.isin(range(6)).all().all():
        raise ValueError("Require ten integer ratings from 0 to 5 per assessment")
    return (1 / (1 / (ratings + 1)).mean(axis=1)).round(12)


def expert_agreement(scores):
    expert = pd.read_csv(DATA / "expert_ratings.csv", index_col="id")
    assert len(expert) == 25 and expert.index.is_unique
    y = expert_scores(expert).to_numpy()
    comparisons = scores.loc[expert.index, ["score", *MODELS]]
    rows = []
    for name, col in comparisons.items():
        z = col.to_numpy()
        diff = y - z
        rows.append(dict(model=name, tau=tau(y, z), rho=spearmanr(y, z).statistic,
                         r=pearsonr(y, z).statistic, mae=np.abs(diff).mean(),
                         rmse=np.sqrt(np.mean(diff ** 2))))
    results = pd.DataFrame(rows).set_index("model")
    z = comparisons.score.to_numpy()
    indices = np.random.default_rng(SEED).choice(len(y), size=(10000, len(y)))
    draws = [tau(y[idx], z[idx]) for idx in indices]
    results.loc["score", ["lower", "upper"]] = np.quantile(draws, [.025, .975])
    results.to_csv(OUT / "expert_agreement.csv")
    ranks = scores.score.rank(ascending=False)
    comparisons.assign(expert=y, gap=abs(y-z), dev_rank=ranks).to_csv(OUT / "expert_predictions.csv")


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    for split in ["dev", "test"]:
        scores = pd.read_csv(DATA / f"salience_1_to_6_{split}.csv", index_col="id",
                             float_precision="round_trip")
        assert scores.index.is_unique and scores.n_models.eq(len(MODELS)).all()
        rebuilt = [round(fsum(v) / len(v), 12) for v in scores[MODELS].to_numpy()]
        np.testing.assert_array_equal(scores.score, rebuilt)
        if split == "dev":
            dev = scores
    expert_agreement(dev)
    pairs = []
    i, j = np.triu_indices(len(dev), k=1)
    for a, b in combinations(MODELS, 2):
        x, y = dev[a].to_numpy(), dev[b].to_numpy()
        product = (x[i] - x[j]) * (y[i] - y[j])
        pairs.append(dict(first=a, second=b, tau=tau(x, y), r=pearsonr(x, y).statistic,
                          concordant=(product > 0).mean(), discordant=(product < 0).mean(),
                          tied=(product == 0).mean()))
    pd.DataFrame(pairs).to_csv(OUT / "intermodel.csv", index=False)
    print("Verified the 2,500 ensemble scores and evaluated the expert pilot.")


if __name__ == "__main__":
    run()
