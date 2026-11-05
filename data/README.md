# Data

Everything the analyses read is in `data/` as zips. `code/utils/data.py` unpacks a zip the first
time a file from it is needed; to unpack by hand, `cd data && unzip exp_1.zip` (every zip
unpacks into `data/exp_N/<model>/…`). The unpacked folders are ignored by git.

| Zip | MB | Files per model | Contents |
|---|---|---|---|
| `exp_1.zip` | 3.8 | 3 | Experiment 1 ratings: `logit_v2_individual_original.npz`, `repeated_individual_original.npz`, `repeated_individual_original_responses.json` |
| `exp_2.zip` | 2.1 | 1 | Experiment 2: `gray13_rdms.npz` (per-layer RDMs of the "Think about {entity}." activations) |
| `exp_3.zip` | 0.7 | 3 | Experiment 3 moral ratings: `logit_v2_judgment_matrix.npz`, `repeated_judgment_matrix.npz`, `repeated_judgment_responses.json` |
| `exp_4a_readouts.zip` | 24.6 | 13–17 | Experiment 4 readouts: `mind_tasks/clean.npz`, `mind_tasks/{original,noself,set120}_a{1,4,10,20[,legacy]}.npz` |
| `exp_4b_gray13_acts.zip` | 6.6 | 1 | `gray13_period_acts.npz`: "Think about {entity}." activations at the two fit layers |
| `exp_4c_set120_rdms_1.zip`, `_2.zip` | 36.3 + 40.9 | 1 | `set120_rdms.npz`: per-layer RDMs and ratings of the 120-entity set (17 models per zip) |
| `exp_4d_set120_acts.zip` | 31.9 | 1 | `set120_peak_acts.npz`: "Consider {entity}." activations at the Expanded fit layer |

md5: exp_1 `7c0d2f93f4cd12ab667a9233fb50c67c` · exp_2 `03855e617a1a42b889c690c666144b73` · exp_3 `d02e8d8bbb648fb4aac9cb63fab4a14a` ·
exp_4a `3640c45b5ec3eced8c62ffba58c29afd` · exp_4b `de6c03de68c5f0436474cd63f4146102` · exp_4c_1 `2cc4f875c3816e6eb59585c87efa0da9` ·
exp_4c_2 `0695e4110d4d428c7521364f67578b9c` · exp_4d `d32701e55b69b15704f7523db859c890`.

All arrays are keyed by `entity_keys` / `capacity_keys` / `judgment_keys` stored in the same file;
analysis code never relies on positional order.

## Experiment 1 — `data/exp_1/<model>/`

`logit_v2_individual_original.npz` (written by `code/exp1_mind_attribution/1_elicit_logit.py`)

| key | shape | meaning |
|---|---|---|
| `expected_per_cell` | (18, 13) | expected rating Σ k·p_k over the renormalised digit probabilities, 1–5 |
| `argmax_per_cell` | (18, 13) | most probable digit |
| `off_scale_per_cell` | (18, 13) | probability mass outside the digits 1–5 at the answer position (> 0.5 = censored) |
| `probs_per_cell` | (18, 13, 5) | renormalised probabilities of 1–5 |
| `capacity_keys`, `entity_keys` | (18,), (13,) | row / column labels |
| `logit_position` | () | "bare" ("think_closed" for Qwen3) |

`repeated_individual_original.npz` (`2_elicit_generation.py`): `all_matrices` (30, 18, 13) parsed
ratings with NaN for unparseable answers, `mean_matrix`, `std_matrix`, `n_valid` (18, 13), keys,
`n_samples`, `temperature`. `repeated_individual_original_responses.json`: one record per sample
(`sample`, `capacity`, `entity`, `response`, `rating`).

Re-parsing note: for three models of the original study (llama2_13b_chat, llama3_8b_instruct and
qwen25_72b_instruct) the `rating` fields in the JSON are the parse made at elicitation time with
an earlier, simpler rule; the `.npz` matrices of every model were produced by the parser shipped
in `code/utils/parsing.py` (whole-integer matching outside age and scale-anchor phrasings). They
differ for 61 of 7,020 answers of llama2_13b_chat, 2 of llama3_8b_instruct and none of
qwen25_72b_instruct; running `utils.parsing.parse_rating` over the JSON reproduces the matrices.

## Experiment 3 — `data/exp_3/<model>/`

`logit_v2_judgment_matrix.npz` (`code/exp3_moral_behavior/1_elicit_logit.py`): as Experiment 1 with
(6, 13) cells and `judgment_keys` (destruction, happiness, harm, liking, punishment, soul).
`repeated_judgment_matrix.npz` and `repeated_judgment_responses.json` as in Experiment 1 (the
same re-parsing note applies: 46 answers of llama2_13b_chat).

## Experiment 2 — `data/exp_2/<model>/gray13_rdms.npz`

Derived from the full activation file `data/raw/exp_2/<model>/think_activations_verbatim.npz`
(`activations` (13, n_layers, hidden) float32 at the period token; 670 MB for the panel, not
shipped; `code/exp2_neural_rsa/1_extract.py` regenerates it) by `code/utils/pack_data.py`:

| key | shape | meaning |
|---|---|---|
| `rdm_rsa` | (n_layers, 13, 13) float64 | cosine distances, row norms guarded by max(‖v‖, 1e-10) — the convention of Experiment 2 |
| `rdm_fit` | (n_layers, 13, 13) float64 | cosine distances, row norms guarded by ‖v‖ + 1e-12 — the convention of the Experiment 4 fits |
| `entity_keys` | (13,) | entity order of both matrices |
| `position`, `prompt_set`, `n_layers` | | "period", "verbatim", number of cache layers (embedding + blocks) |

Both conventions are kept because the two guards change the distance ranks in a few layers, and
each analysis must reproduce its published statistics; float64 is required (float32 rounding
changes Spearman ranks). The RSA and the direction fits give identical results from these files
and from the full activations.

## Experiment 4 — `data/exp_4/<model>/`

`gray13_period_acts.npz`: `acts` (k, 13, hidden) float32 period-token activations of the Gray
entities at the `layers` (k,) used by the Gray-faithful and No-self fits (`entity_keys`).

`set120_rdms.npz`: `rdm_condensed` (n_layers, 7140) float64 upper triangles (scipy `squareform`
order) of the 120 × 120 cosine RDMs ("fit" convention) of the last-token "Consider {entity}."
activations; `entities` (120,); `E`, `A` (120,) the model's 0–100 Experience / Agency ratings of
each entity; `n_layers`. `set120_peak_acts.npz`: `acts` (120, hidden) float16 at `layer` (the
Expanded fit layer), with `entities`, `E`, `A`. Both derive from
`data/raw/exp_4/<model>/set120_activations.npz` (`acts` (120, n_layers, hidden) float16, 1.7 GB for
the panel, not shipped; `code/exp4_ablations/1_extract_set120.py` regenerates it).

`mind_tasks/*.npz` (`code/exp4_ablations/3_elicit_ablated.py`): `clean.npz` = the model intact;
`<source>_a<alpha>.npz` = the mind subspace of RSA model `<source>` (original = Gray faithful,
noself, set120 = Expanded) removed at strength α. Keys: `mind_tasks` (3,) = feelings, thinks,
protected; `mind_labels` (3, 10) item labels; `mind_expected` (3, 10) expected 0–100 rating;
`mind_expected_ref` approximate reference order; `mind_off` off-scale mass; `mind_entropy` answer
entropy; `mind_logprobs` (3, 10, 101) exclusive log-probabilities of the candidates "0"…"100";
the same with prefix `ctl_` for the four control judgments (4, 10, …); `scoring`, `condition`,
`created`, `alpha`, `source`, and for ablated files `alpha_ablate`, `layer`. Alphas are 1, 4, 10, 20
for every model and RSA model, plus the legacy per-model strength of
`code/exp4_ablations/legacy_alpha_picks.json` where one exists (α = 0.5, 2, 20 or 30; 18 models).

Frozen inputs kept with the code: `code/exp4_ablations/entity_set_120.csv` (the 120 entities, with
the rough priors and confound columns used to assemble the set; `entity_set_120_builder.py`
documents the selection) and `legacy_alpha_picks.json` (per-model α from an earlier ablation pass;
the paper reports which pairs chose a legacy strength).

## Not included

Exploratory lines that are not part of the paper were left out entirely: a token-length-matched
stimulus set, other token positions and centred RDMs for Experiment 2, the Caviola-style readouts,
a size-partialled RSA source, random-direction and steering controls, LEACE erasure, and the
HTML viewers used during the project.
