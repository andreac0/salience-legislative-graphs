# Data dictionary

The package uses four local source files. The three CSVs are unmodified copies. The fourth packaged CSV is a minimal, normalized extract of the supplied workbook. UTF-8 identifiers are the join keys. Keep row order, column order and numeric precision unchanged when reproducing the seeded fits.

| Packaged file | Rows | Source and content |
| --- | ---: | --- |
| `model_features.csv` | 2,500 | Provision identifiers, split, reference score and 50 predictors |
| `salience_1_to_6_dev.csv` | 2,000 | Four model scores, model count and ensemble score on development |
| `salience_1_to_6_test.csv` | 500 | Same fields on test |
| `expert_ratings.csv` | 25 | Columns A–K from the Expert scores sheet of `manual_scores_harmonic.xlsx`, with row 4 as header |

The expert extract retains only provision IDs and the ten original ratings. The separator between act and provision is normalized from the first hyphen to a hash. N1–N10 become C1–C10. Previously computed workbook scores, gaps and document metadata are omitted. The analysis adds one to each rating and computes the harmonic mean of all ten. Maintainers can regenerate the extract with `python export_expert.py PATH_TO_WORKBOOK` from the package root. The workbook is unnecessary for normal reproduction.

## Identifiers and outcomes

- `id` uniquely identifies a provision. The prefix before the first `#` identifies the legislative act.
- `split` is either `dev` or `test`. The development subset is divided at runtime. There is no overlap in provision IDs.
- `score` is the equal-weight mean of the four supplied 1–6 assessor scores, rounded to 12 decimal places. `n_models` is four throughout. Neither the target nor any individual LLM score is a predictor.
- The four assessor columns are GPT-4.1-mini, GPT-5.4-mini, Mistral-Large-3 and Kimi-K2.6. A row is a provision, not an individual model call.

## Predictors

| Group | Columns |
| --- | --- |
| Topology (13) | `eigenvector`, `pagerank`, `hub`, `authority`, `katz`, `out_degree`, `in_degree`, `degree`, `relative_in_degree`, `closeness`, `betweenness`, `harmonic`, `disruption` |
| Text (7) | `word_count` (distinct non-stopwords), `gulpease`, `sentences`, `flesch`, `av_word` (mean word length), `chars`, `density` (fraction of non-stopwords) |
| Act attributes (27) | Eleven `law_type_*` indicators and sixteen `department_*` indicators |
| Time (1) | `distance_in_days` is the archived publication age in days, fixed for the replication |
| Judicial citations (2) | `number_of_citations` counts citation relationships. `other_citations` indicates a positive count |

The provision IDs include attachments. Citations count recorded relationships, which can include multiple links from a judgment. A zero means no recorded citation in this collection. The statistical pipeline consumes the stored input values and does not infer a publication date, graph snapshot or a distinct count of judgments from them.
