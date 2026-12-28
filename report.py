"""Generate manuscript tables and figures from local experiment outputs."""
import os

from run_results import CENTRALITIES, OUT, ROOT, SEED, read_data

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from assessments import MODELS

SETS = ["centralities", "pair", "words", "gulpease", "sentences", "flesch", "av_word",
        "chars", "density", "distance_in_days", "number_of_citations", "base",
        "act_density", "indicator", "count"]


def number(value, bold=False):
    label = f"{value:.3f}"
    return r"\textbf{" + label + "}" if bold else label


def render(index, rows):
    template = (ROOT / "templates" / f"table{index}.tex").read_text()
    for i, cells in enumerate(rows):
        marker = f"@@{i}@@"
        if template.count(marker) != 1:
            raise ValueError(f"Unknown row {i} for table {index}")
        template = template.replace(marker, " & ".join(cells))
    if "@@" in template:
        raise ValueError(f"Unfilled cells in table {index}")
    (OUT / f"table{index}.tex").write_text(template)


def tables():
    pairs = pd.read_csv(OUT / "intermodel.csv")
    lookup = {frozenset([row.first, row.second]): [number(row.tau), number(row.r)]
              for row in pairs.itertuples()}
    order = [(1, 0), (1, 3), (1, 2), (0, 3), (0, 2), (3, 2)]
    render(2, [lookup[frozenset([MODELS[i], MODELS[j]])] for i, j in order])
    expert = pd.read_csv(OUT / "expert_agreement.csv", index_col="model")
    render(3, [[number(expert.loc[model, field]) for field in ("tau", "rho", "r")]
               for model in ["score", *MODELS]])
    render(5, [])  # Definitions only.
    dev = pd.read_csv(OUT / "development.csv")
    primary = dev[dev.seed == SEED].set_index("model")
    test = pd.read_csv(OUT / "test.csv").set_index(["sample", "model"])
    chosen = pd.read_csv(OUT / "selection.csv", index_col="family").model
    for table, keys in [(6, SETS[:11]), (7, SETS[11:])]:
        rows = []
        subset = keys if table == 6 else SETS
        winners = {primary.loc[[family + "_" + k for k in subset]].validation_tau.idxmax()
                   for family in ["lasso", "mlp"]}
        for key in keys:
            cells = []
            for family in ["lasso", "mlp"]:
                name = f"{family}_{key}"
                row = primary.loc[name]
                if family == "mlp":
                    cells.append(row.widths.replace("x", ", "))
                cells.extend([number(row.train_mae), number(row.validation_mae),
                              number(row.validation_tau, name in winners)])
            if table == 7:
                ts = dev.loc[dev.model == "mlp_" + key, "validation_tau"]
                cells.append(f"{ts.min():.3f}--{ts.max():.3f}")
            rows.append(cells)
        render(table, rows)

    rows = []
    for key in SETS:
        cells = []
        for family in ["lasso", "mlp"]:
            name = f"{family}_{key}"
            row = test.loc[("all", name)]
            cells.extend([number(row.mae), number(row.tau, name == chosen[family]),
                          number(test.loc[("unseen", name), "tau"])])
        rows.append(cells)
    render(8, rows)


def figures():
    dev, test = read_data()
    matrix = dev[CENTRALITIES + ["score"]].corr(method="kendall")
    matrix.to_csv(OUT / "correlations.csv")
    labels = ["Eigenvector", "PageRank", "HITS hub", "HITS authority", "Katz", "Out-degree",
              "In-degree", "Degree", "Relative in-degree", "Closeness", "Betweenness",
              "Harmonic", "Disruption", "Salience"]
    fig, ax = plt.subplots(figsize=(11, 9.5), layout="constrained")
    im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0, pad=6)
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(value) > .63 else "#172331")
    fig.colorbar(im, ax=ax, shrink=.8, label=r"Kendall's $\tau_b$")
    fig.savefig(OUT / "salience_correlations.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    predictions = pd.read_csv(OUT / "test_predictions.csv", index_col="id")
    chosen = pd.read_csv(OUT / "selection.csv", index_col="family").model
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for frame, title, color in [(dev, "Development", "#206680"), (test, "Test", "#b65123")]:
        axes[0].hist(frame.score, bins=np.linspace(1, 6, 21), label=title, color=color,
                     histtype="step", lw=2, weights=np.full(len(frame), 100 / len(frame)))
    axes[0].set(xlabel="LLM reference score", ylabel="Provisions (%)", title="Score distributions")
    axes[0].legend(frameon=False)
    ax = axes[1]
    ax.scatter(predictions.score, predictions[chosen["mlp"]], alpha=.52, color="#206680",
               edgecolors="none", s=12)
    ax.plot([1, 6], [1, 6], color="#b65123", ls="--", lw=1.5)
    ax.set(xlabel="LLM reference score", ylabel="Predicted score", title="Selected MLP on test")
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "diagnostics.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def run():
    tables()
    figures()
    print(f"Generated six tables and two figures in {OUT.name}/")


if __name__ == "__main__":
    run()
