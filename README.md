# Beyond Centrality

**Assessing Legislative Salience through Knowledge Graphs**

This replication package compares 13 legislative centralities with lasso regression and multilayer perceptrons (MLPs) on 2,500 Italian legislative provisions. The prediction target is an ensemble of four language-model scores. A separate pilot compares this ensemble with one expert's ratings on 25 development provisions.

The package runs offline once the dependencies are installed. All numerical inputs are in [data](data/README.md). No database, credentials, LLM calls or manuscript checkout are needed.

## Reproduce the results

From the repository root, create a Python environment and run the complete analysis.

```bash
conda env create -f environment.yml
conda activate legislative-salience
python reproduce.py --check
```

Alternatively, use Python 3.12.9 and pip.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --check
```

The runner uses four CPU workers by default. Use `--jobs 1` for a single worker. Add `--pdf` to build `outputs/report.pdf` with latexmk and pdfLaTeX. Without TeX, the run still creates all table fragments and PDF figures.

## Main comparison

The highest validation Kendall agreement determines the selected model within each family. Both families select PageRank, total degree, word count, lexical density, law type, department, the judicial-citation indicator and the judgment-citation count.

| Method | Validation τᵦ | Test τᵦ | Test MAE | Test τᵦ on unseen acts |
| --- | ---: | ---: | ---: | ---: |
| Total degree | 0.503 | 0.327 | — | 0.329 |
| Selected lasso | 0.543 | 0.381 | 0.574 | 0.313 |
| Selected MLP (90, 90, 90) | 0.643 | 0.521 | 0.426 | 0.470 |

MAE is measured in points on the 1–6 salience scale. Total degree provides a ranking only. The test sample has 500 provisions from 469 acts. The unseen-act subset has 354 provisions from 350 acts absent from development. It is a subset of the provision-level split.

The selected MLP's test advantage in τᵦ is 0.194 over total degree and 0.140 over the selected lasso. The respective 95% paired bootstrap intervals are [0.127, 0.262] and [0.102, 0.179]. Resampling whole acts preserves dependence among provisions of the same act. The intervals condition on the trained fits and exclude selection and training variation.

## Reproduction coverage

| Manuscript item | What the package supplies |
| --- | --- |
| Table 2 | Six pairs of LLMs, Kendall and Pearson agreement, and proportions of concordant, discordant and tied pairs |
| Table 3 | Expert comparison, correlations, errors, ranks and a paired bootstrap interval |
| Table 5 | Lexical definitions as a static typesetting template |
| Tables 6–7 | Training and validation results on 15 matched feature sets, chosen widths and seed sensitivity |
| Table 8 | All 30 fitted models on test and on the subset of previously unseen acts |
| Figure 5 | Recomputed development Kendall matrix and heatmap |
| Additional diagnostics | Development and test score distributions and a test prediction plot |

The released scores are already aggregated within each LLM. They do not identify the ten underlying LLM ratings. Tables 1 and 4 require those ratings and cannot be recovered from aggregate scores. The original graph edges, population sampling matrix, per-provision topics, LLM inputs and raw model responses are outside the four supplied source files. Graph extraction, clustering, annotation, the original coverage plots and the non-statistical diagrams are therefore outside this replication. The recorded features and sample membership are held fixed.

## Workflow

1. `python assessments.py` checks the ensemble mean against the supplied score for every provision. It computes intermodel statistics on the 2,000 development provisions. It recodes the expert's ten ratings from 0–5 to 1–6 and takes their harmonic mean. The expert interval uses 10,000 paired provision resamples with seed 42.
2. `python run_results.py` uses the recorded row order and a shuffled 1,600/400 development split with seed 42. Each input set uses a training-only robust scaler. LassoLars uses α = 0.1. The MLP search evaluates 12 architectures for each of 15 feature sets at seed 42. Its internal early-stopping sample comes from the training partition. MLP estimates are clipped to [1, 6]. Lasso estimates are unbounded.
3. Widths and feature sets are selected on validation by τᵦ. The selected width for each input set is also fitted at seeds 43–46 for sensitivity analysis. These repeats never enter selection. The original seed-42 fits predict the 500 test rows without refitting. Test intervals use 10,000 paired act resamples and seed 42.
4. `python report.py` renders the tables from the result CSVs and creates the figures. To compile the report separately, run `latexmk -pdf -outdir=outputs report.tex`.
5. `python -m unittest -v test_replication` checks the completed run. The data manifest and reference files are used for verification only. The training scripts never read the reference results.

## Output files

Each run writes to `outputs/`. Rerunning replaces the generated files. The [reference](reference/) directory holds the checked table fragments and selected numerical summaries for comparison.

| Output | Contents |
| --- | --- |
| `inputs.csv`, `selection.csv` | Ordered model inputs and validation selections |
| `mlp_search.csv` | 180 architecture trials and the winner for each feature set |
| `development.csv`, `development_predictions.csv` | Metrics and predictions from 15 lasso fits and 75 MLP fits including seed repeats |
| `test.csv`, `test_predictions.csv` | Test metrics and predictions, with act overlap indicators |
| `centralities.csv`, `correlations.csv` | Individual rank associations and the full development matrix |
| `intermodel.csv`, `expert_agreement.csv`, `expert_predictions.csv` | Assessment statistics and paired expert observations |
| `bootstrap.csv` | Test percentile intervals for rank agreement and paired differences |
| `table*.tex`, `salience_correlations.pdf`, `diagnostics.pdf` | Generated publication material |

## Reproducibility notes

The reference run used CPython 3.12.9 on Linux x86-64. The runner limits BLAS and OpenMP threads per worker. Numerical libraries and CPU instruction sets can still affect early stopping and architecture selection. If a reference check fails, compare the architecture grid and seed results before interpreting a change. The reference checks compare the rendered tables at publication precision and the saved numerical summaries to absolute tolerance 1e-8.

The expert pilot assesses the reference ensemble. The model experiments assess agreement with that reference. The sampling design and the availability of multiple provisions from the same act limit generalization to other collections.
