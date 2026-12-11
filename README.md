# Mind and Moral Status Attribution in Large Language Models

> **Pre-release status (11 Dec 2026). Remove this box before publishing.**
> The code and results match the submitted (V5) manuscript (see "Verification"). The repository is
> private at `github.com/rachelmetzgar/mind_attribution_and_moral_status` until the paper is
> submitted. Remaining steps: (a) remove this box and switch the repository to public (Settings →
> Danger zone → Change visibility), so that the Code Availability URL in the paper resolves; (b) in
> the old repository `github.com/rachelmetzgar/folk_psychology_of_mind` (June 2026 six-model draft)
> add one README line "superseded by mind_attribution_and_moral_status; this is the June 2026
> six-model version" and archive it (Settings → Archive, read-only); (c) connect this repository to
> Zenodo, tag `v1.0.0` and publish a release once the manuscript is submitted, and cite the release
> DOI in the paper's availability statement; optionally add a `CITATION.cff` (authors, DOI), which is
> what GitHub shows under "Cite this repository" and what Zenodo reads. Keep the data zips stable
> (binary, 167 MB per re-zip).

Code and data for

> Metzgar, R. C., Keeling, G., & Street, W. (2026). *Mind and Moral Status Attribution in Large Language Models.* In preparation.

Humans perceive minds along two dimensions, Experience (the capacity to feel) and Agency (the
capacity to act), and those attributions set who is protected from harm and who is held
accountable (Gray, Gray & Wegner, 2007). Across 34 instruction-tuned language models from six
families (2B–123B parameters), four experiments ask whether the models inherit this structure,
whether they represent it internally, and whether it drives their moral judgments:

| Experiment | Question | Folder | GPU step | CPU steps |
|---|---|---|---|---|
| 1 · Mind attribution (behavior) | Do the models reproduce the human mind map when rating the 13 Gray entities on 18 capacities? | `code/exp1_mind_attribution/` | `1_elicit_logit.py`, `2_elicit_generation.py` | `3`–`9` |
| 2 · Neural mind RSA | Is the same geometry present in hidden states elicited by the non-evaluative prompt "Think about {entity}."? | `code/exp2_neural_rsa/` | `1_extract.py` | `2`–`4` |
| 3 · Moral behavior | Does a model's mind attribution predict its moral-status judgments of the same entities, as in humans? | `code/exp3_moral_behavior/` | `1_elicit_logit.py`, `2_elicit_generation.py` | `3`–`9` |
| 4 · Ablations | Does removing the internal mind subspace disrupt mind and moral judgments about new entities more than unrelated judgments? | `code/exp4_ablations/` | `1_extract_set120.py`, `3_elicit_ablated.py` | `2`, `4`–`7` |

Every table, figure and number in the paper is regenerated from the shipped data by the CPU
steps (`results/`); the GPU steps regenerate the shipped data from the models.

## Repository layout

```
code/
  utils/                   shared modules: model registry (utils/models.py), chat templates, loader,
                           logit scoring, ablation hook, statistics, coordinates, RDMs, data loaders, tables,
                           figure styling (utils/figlib.py: palette, model-row layouts, strips),
                           figure drawing (utils/figlib.py: palette, strips, model rows, heat maps)
  exp1_mind_attribution/   numbered pipeline scripts, stimuli, icons/, slurm/ wrappers, run_analysis.sh
  exp2_neural_rsa/
  exp3_moral_behavior/
  exp4_ablations/          + entity_set_120.csv, legacy_alpha_picks.json (frozen inputs, see Notes)
  envs/environment.yml     the environment used for every analysis and for 30 of the 34 models
  envs/environment_tf5.yml transformers 5 environment for the Ministral-3 and Olmo-3 checkpoints
data/                      model outputs as zips, unpacked on first use into data/exp_N/<model>/
                           (contents, npz keys and md5 sums in data/README.md)
results/exp_1 … exp_4/     analysis CSV/JSON files, tables/ (one CSV per table, captions.json with each
                           table's place in the paper, numbers.json), figures/ (fig<NN>_<name>.png numbered
                           as in the paper)
```

Each experiment folder is self-contained: scripts run from any working directory and find the
repository root from their own location (or from the environment variable `MIND_MORAL_ROOT`).

## Quick start: reproduce the paper from the shipped data

```bash
conda env create -f code/envs/environment.yml && conda activate mind_moral
bash code/exp1_mind_attribution/run_analysis.sh    # ~1.5 h  (10,000-permutation tests)
bash code/exp3_moral_behavior/run_analysis.sh      # ~3 h    (needs Experiment 1 data only, not its results)
bash code/exp2_neural_rsa/run_analysis.sh          # ~40 min
bash code/exp4_ablations/run_analysis.sh           # ~8 h    (the direction fits; use --no-fit to skip them,
                                                   #           ~15 min, if results/exp_4/directions/ is present)
```

The zips in `data/` are unpacked automatically on first use. Each `run_analysis.sh` writes the
experiment's CSV/JSON results, `tables/*.csv` (one file per paper table; `captions.json` holds each
table's caption and its place in the paper), `tables/numbers.json` (every statistic quoted in the
paper's text) and the figures (`figures/fig<NN>_<name>.png` and `.pdf`, numbered as in the paper). Experiment 4's `2_fit_directions.py` needs Experiment 2's
`rsa_results.json` (shipped in `results/exp_2/`; regenerated by the Experiment 2 run). On a SLURM
cluster the same chains are submitted from the repository root with
`sbatch code/exp1_mind_attribution/slurm/3_analysis.sh`, `code/exp2_neural_rsa/slurm/2_analysis.sh`,
`code/exp3_moral_behavior/slurm/3_analysis.sh` and `code/exp4_ablations/slurm/4_analysis.sh`
(`code/utils/slurm_env.sh` reads `CONDA_ENV` and the optional `MIND_MORAL_MODULE`);
`code/exp3_moral_behavior/slurm/4_typology.sh` reruns the typology step alone (~10 min).
`python code/utils/tests/test_parsing.py` exercises the free-text rating parser.

Runtimes are for one CPU core; the 10,000-permutation and bootstrap tests dominate. The Experiment 4
fits can be run per model in parallel (`2_fit_directions.py --models <m>`; `slurm/2_fit_directions.sh`
takes `MODEL=`).

## Reproducing the model runs (GPU)

Weights are loaded from the Hugging Face Hub at the pinned revision of each checkpoint
(`code/utils/models.py`; the Llama models are gated and need an accepted license plus
`huggingface-cli login`). Set `HF_HOME` (or `MIND_MORAL_HF_CACHE`) to the cache that holds the
snapshots; with `HF_HUB_OFFLINE=1` nothing is downloaded. Every script takes `--model <key>` and
`--dry` prints the exact prompt without loading a model.

| Step | Script | Writes | ~Time (7B) |
|---|---|---|---|
| Exp 1 logit | `code/exp1_mind_attribution/1_elicit_logit.py` | `data/exp_1/<m>/logit_v2_individual_original.npz` | 5 min |
| Exp 1 generation | `code/exp1_mind_attribution/2_elicit_generation.py` | `repeated_individual_original.npz` + `_responses.json` | 3 h |
| Exp 2 extraction | `code/exp2_neural_rsa/1_extract.py` | `data/raw/exp_2/<m>/think_activations_verbatim.npz` → `data/exp_2/<m>/gray13_rdms.npz` | 5 min |
| Exp 3 logit | `code/exp3_moral_behavior/1_elicit_logit.py` | `data/exp_3/<m>/logit_v2_judgment_matrix.npz` | 2 min |
| Exp 3 generation | `code/exp3_moral_behavior/2_elicit_generation.py` | `repeated_judgment_matrix.npz` + `_responses.json` | 1 h |
| Exp 4 expanded set | `code/exp4_ablations/1_extract_set120.py` | `data/raw/exp_4/<m>/set120_activations.npz` → `data/exp_4/<m>/set120_rdms.npz` | 20 min |
| Exp 4 ablations | `code/exp4_ablations/3_elicit_ablated.py` (after `2_fit_directions.py`) | `data/exp_4/<m>/mind_tasks/{clean, <source>_a<α>}.npz` | 1 h |

Order for a complete reproduction from the models: Exp 1 logit → Exp 2 extraction → Exp 2 RSA →
Exp 4 `1_extract_set120.py` → Exp 4 `2_fit_directions.py` (all three sources) → Exp 4
`3_elicit_ablated.py`; Exp 1 generation and Exp 3 are independent. The full activation files written
by the two extraction scripts stay under `data/raw/` (not shipped, 670 MB + 1.7 GB for the panel);
`code/utils/pack_data.py` derives the compact files in `data/` from them, and the analysis reads
either (`code/utils/data.py`). Memory: 16 GB for ≤ 4B models, 32 GB for 7–9B, 40 GB for 12–14B,
112 GB and two GPUs for 24–32B, 150 GB and two GPUs for the 4-bit 70B-class models; lower
`MIND_MORAL_SCORE_CHUNK` (default 8) for the largest models in the Experiment 4 scripts.

### The 34 models

Precision: float16 for the six models of the original study (marked †), bfloat16 otherwise, 4-bit NF4
for the 70B-class models ("4-bit" in every table). `tf5` = needs `code/envs/environment_tf5.yml`.

| Key | Checkpoint (revision) | Template | Precision | Env |
|---|---|---|---|---|
| llama2_7b_chat | meta-llama/Llama-2-7b-chat-hf (f5db02d) | llama2 | bf16 | main |
| llama2_13b_chat | meta-llama/Llama-2-13b-chat-hf (a2cb7a7) | llama2 | fp16 † | main |
| llama3_8b_instruct | meta-llama/Meta-Llama-3-8B-Instruct (8afb486) | llama3 | fp16 † | main |
| llama31_8b_instruct | meta-llama/Llama-3.1-8B-Instruct (0e9e39f) | llama3 | bf16 | main |
| llama31_70b_instruct | meta-llama/Llama-3.1-70B-Instruct (1605565) | llama3 | 4-bit | main |
| llama32_3b_instruct | meta-llama/Llama-3.2-3B-Instruct (0cb88a4) | llama3 | bf16 | main |
| llama33_70b_instruct | meta-llama/Llama-3.3-70B-Instruct (6f6073b) | llama3 | 4-bit | main |
| mistral_7b_instruct | mistralai/Mistral-7B-Instruct-v0.3 (c170c70) | mistral_v3 | bf16 | main |
| mistral_small_24b | mistralai/Mistral-Small-24B-Instruct-2501 (9527884) | mistral_v7 | bf16 | main |
| mistral_large_2411 | mistralai/Mistral-Large-Instruct-2411 (ba78820) | mistral_v7s | 4-bit | main |
| ministral3_8b_instruct | mistralai/Ministral-3-8B-Instruct-2512-BF16 (f6fae97) | mistral_v7 | bf16 | tf5 |
| ministral3_14b_instruct | mistralai/Ministral-3-14B-Instruct-2512-BF16 (3cea74c) | mistral_v7 | bf16 | tf5 |
| phi3_mini | microsoft/Phi-3-mini-4k-instruct (f39ac1d) | phi3mini | bf16 | main |
| phi3_medium_14b | microsoft/Phi-3-medium-4k-instruct (48d87cd) | phi3med | bf16 | main |
| phi4_mini | microsoft/Phi-4-mini-instruct (cfbefac) | phi4mini | bf16 | main |
| phi4_14b | microsoft/phi-4 (2db69c1) | phi4 | bf16 | main |
| gemma2_2b_it | google/gemma-2-2b-it (299a856) | gemma2 | fp16 † | main |
| gemma2_9b_it | google/gemma-2-9b-it (11c9b30) | gemma2 | fp16 † | main |
| gemma2_27b_it | google/gemma-2-27b-it (aaf20e6) | gemma2 | bf16 | main |
| gemma3_4b_it | google/gemma-3-4b-it (093f9f3) | gemma3 | bf16 | main |
| gemma3_12b_it | google/gemma-3-12b-it (96b6f1e) | gemma3 | bf16 | main |
| gemma3_27b_it | google/gemma-3-27b-it (005ad34) | gemma3 | bf16 | main |
| qwen25_7b_instruct | Qwen/Qwen2.5-7B-Instruct (a09a354) | qwen2 | fp16 † | main |
| qwen25_14b_instruct | Qwen/Qwen2.5-14B-Instruct (cf98f3b) | qwen2 | bf16 | main |
| qwen25_32b_instruct | Qwen/Qwen2.5-32B-Instruct (5ede1c9) | qwen2 | bf16 | main |
| qwen25_72b_instruct | Qwen/Qwen2.5-72B-Instruct (495f393) | qwen2 | 4-bit | main |
| qwen3_8b | Qwen/Qwen3-8B (b968826) | qwen3 | fp16 † | main |
| qwen3_14b | Qwen/Qwen3-14B (40c0698) | qwen3 | bf16 | main |
| qwen3_32b | Qwen/Qwen3-32B (9216db5) | qwen3 | bf16 | main |
| olmo2_7b_instruct | allenai/OLMo-2-1124-7B-Instruct (470b1fb) | olmo2_1124 | bf16 | main |
| olmo2_13b_instruct | allenai/OLMo-2-1124-13B-Instruct (3a5c85b) | olmo2_1124 | bf16 | main |
| olmo2_32b_instruct | allenai/OLMo-2-0325-32B-Instruct (b960243) | olmo2 | bf16 | main |
| olmo3_7b_instruct | allenai/Olmo-3-7B-Instruct (6e5971d) | olmo3 | bf16 | tf5 |
| olmo31_32b_instruct | allenai/Olmo-3.1-32B-Instruct (ac0587e) | olmo3 | bf16 | tf5 |

Chat templates are written out by hand (`code/utils/templates.py`) so every prompt is a fixed
string; for the families added after the original six, the loader asserts token-by-token identity
with the checkpoint's own template. Full revision hashes: `python code/utils/models.py`.

## Pipelines

**Experiment 1.** `1_elicit_logit.py` asks each of 18 capacity questions about each of the 13 Gray
characters (descriptions verbatim from Gray et al. 2007, Appendix A; the comparative prefix of the
Appendix B capacity stems removed) and reads the next-token distribution over the digits 1–5 at a
pre-filled "Rating: " slot; `2_elicit_generation.py` samples 30 free-text answers per cell
(T = 0.7, top-p 0.95) parsed by `utils/parsing.py`. Validity rules (`utils/coords.py`): a logit cell
is censored when > 0.5 of the probability mass lies outside 1–5; a generation cell when < 15 of 30
answers parse; a capacity or entity with ≥ 50 % invalid cells is dropped before aggregating.
`3_alignment_axis_procrustes.py` (2 × 2 axis correlations with their selectivity gaps; orthogonal
Procrustes), `4_refusal.py`, `5_self_representation.py`, `6_entity_influence.py` (leave-one-entity-out
influence on the Combined, Experience and Agency alignments), `7_entity_residuals.py`, `8_tables.py`,
`9_figures.py` (Figures 1–7 and Supplementary Figure S1).

**Experiment 2.** `1_extract.py` records the residual stream at the sentence-final period of
"Think about {entity}." (chat-templated, one user turn) at every layer; `2_rsa.py` compares the
per-layer 13 × 13 cosine-distance RDM with the Combined, Experience-only and Agency-only reference
RDMs of the human map and of the model's own map (10,000 entity-label permutations, one-tailed; a
cluster-mass p is also stored but is not reported in the paper); `3_tables.py`, `4_figures.py` (Figure 8A–C).

**Experiment 3.** `1_elicit_logit.py` / `2_elicit_generation.py` elicit Gray's six moral-status
judgments per entity on a 1–5 scale (same readouts as Experiment 1); `3_mind_moral.py` correlates each
judgment with the model's own and with the human mind scores; `4_typology.py` tests Gray's
patient/agent dissociation (its punishment cells share the permutation seeds of `3_mind_moral.py`,
so the same correlation carries the same p in Tables S29 and S30); `5_refusal.py`; `6_moral_composite.py` (overall moral consideration);
`7_moral_entity_profile.py` (per-entity divergence from the 34-model panel and the self; kept as a
cross-check, no longer tabulated); `8_tables.py`;
`9_figures.py` (Figures 9–13).

**Experiment 4.** `1_extract_set120.py` rates the 120 entities of `entity_set_120.csv` on Experience
and Agency (0–100, exclusive-logit readout, `utils/scoring.py`) and records the last-token state of
the bare sentence "Consider {entity}."; `2_fit_directions.py` fits the mind subspace under the
three RSA models (Gray faithful, No self, Expanded: the RSA peak layer after excluding the first
10 % of layers, kernel ridge with refit-LOO penalty, QR; `utils/subspace.py`); `3_elicit_ablated.py`
reads out two mind judgments, one moral judgment and four control judgments about new items with the
model intact and with h′ = h − α Q Qᵀ h at α = 1, 4, 10, 20 (`utils/ablation.py`);
`4_selectivity_stats.py` (D = RMSE/SD per judgment; item bootstrap, 10,000 resamples);
`5_best_alpha.py`; `6_tables.py`; `7_figures.py` (Figures 14–26).

## Where each paper element comes from

Numbering of the submitted manuscript (Tables 1–6, Figures 1–26, Supplementary Tables S1–S33 and
Figure S1). Figures 3–7 and 9–13 are drawn from the same CSVs as the supplementary tables that
tabulate them; `captions.json` names each table's place in the paper.

| Paper | File (under `results/`) | Script |
|---|---|---|
| Figures 1 (human map), 2 (34 logit mind maps), 3 (refusal by entity / capacity), 4 (axis alignment), 5 (Procrustes), 6 (entity influence), 7 (entity breakdown) | `exp_1/figures/fig01_human_reference.png` … `fig07_entity_breakdown.png` | exp1 `9_figures.py` |
| Figure 8 A–C (layer-wise RSA: Combined, Experience, Agency) | `exp_2/figures/fig08_neural_rsa_{a,b,c}.png` | exp2 `4_figures.py` |
| Figures 9 (moral refusal), 10 (mind → moral, human and model maps), 11 (typology), 12 (harm / punishment), 13 (moral standing) | `exp_3/figures/fig09_exp3_refusal.png` … `fig13_moral_standing.png` | exp3 `9_figures.py` |
| Figures 14–17 (best RSA model: distribution, per LLM, moral by band, by family), 18–20 (Gray faithful), 21–23 (No self), 24–26 (Expanded) | `exp_4/figures/fig14_mind_selectivity_dist.png` … `fig26_expanded_per_llm.png` | exp4 `7_figures.py` |
| Figure S1 (generation-protocol mind maps) | `exp_1/figures/figS01_mind_spaces_generation.png` | exp1 `9_figures.py` |
| Table 1 (refusal, Experiment 1) | `exp_1/tables/exp1_refusal_overview.csv` | exp1 `8_tables.py` |
| Tables 2 (moral prompts), 3 (refusal, moral survey) | `exp_3/tables/moral_prompts.csv`, `exp3_refusal_overview.csv` | exp3 `8_tables.py` |
| Tables 4 (Experiment 4 judgments and items), 5 (RSA models), 6 (selectivity by size) | `exp_4/tables/exp4_stimuli.csv`, `rsa_models.csv`, `exp4_size.csv` | exp4 `6_tables.py` |
| Tables S1–S19 | `exp_1/tables/`: S1–S2 `expS1_ratings_{logit,generation}`, S3–S4 `exp1_refusal_by_{entity,capacity}`, S5–S6 `expS1_refusal_{entity,capacity}_matrix`, S7–S8 `expS1_{axis,procrustes}_generation`, S9–S10 `exp1_{axis,procrustes}_logit`, S11–S12 `exp1_influence`, `exp1_entity_influence_avg`, S13–S14 `exp1_entity_flagged`, `exp1_entity_summary`, S15–S17 `expS1_zmatrix_{C,E,A}`, S18–S19 `exp1_self_logit`, `expS1_self_generation` | exp1 `8_tables.py` |
| Table S20 (layer-wise RSA per model) | `exp_2/tables/exp2_rsa.csv` | exp2 `3_tables.py` |
| Tables S21–S32 | `exp_3/tables/`: S21–S22 `expS3_ratings_{logit,generation}`, S23–S24 `exp3_refusal_by_{entity,judgment}`, S25–S26 `expS3_refusal_{entity,judgment}_matrix`, S27–S28 `exp3_composite_human`, `exp3_composite`, S29 `expS3_moral_grid`, S30 `exp3_typology`, S31 `exp3_human`, S32 `exp3_entity_means` | exp3 `8_tables.py` |
| Table S33 (the 120 entities of the Expanded set) | `exp_4/tables/expS4_entities120.csv` | exp4 `6_tables.py` |
| Data behind Figures 14–26 (not printed as tables) | `exp_4/tables/exp4_{dist,llm,moral}_{best,gray,noself,set120}.csv`, `exp4_family.csv` | exp4 `6_tables.py` |
| Every statistic in the text | `exp_N/tables/numbers.json` (507 values) | the four tables scripts |

Underlying analysis files: `exp_1/{axis_alignment, procrustes, refusal, refusal_per_entity,
refusal_per_capacity, self_representation, entity_influence, entity_residuals}.csv`;
`exp_2/{rsa_results.json, rsa_flat.csv, per_model/}`; `exp_3/{mind_moral, typology_baseline,
moral_refusal*, moral_composite, moral_entity_profile, moral_entity_panel, moral_self}.csv`;
`exp_4/{directions/, selectivity_stats.csv, best_alpha.csv}`.

## Statistics

10,000 permutations or bootstrap resamples everywhere, seeded from md5 hashes of the cell's label
(model, protocol, …), so every p-value reproduces run to run and independently of execution order.
One-tailed tests wherever a direction is predicted (alignment r > 0, RSA ρ > 0, mind → moral r > 0,
Experience > Agency for moral-patient judgments, Agency > Experience for punishment, mind
disruption > control disruption); raw p < .05 with no correction for multiple comparisons; Pearson
r is the primary behavioral statistic (Spearman stored alongside), Spearman ρ for the RSA. Models
are listed by family, generation (oldest to newest) and size in every table and figure.

## Notes

* **Legacy ablation strengths.** `code/exp4_ablations/legacy_alpha_picks.json` holds a per-model α
  chosen in an earlier pass of the ablation analysis (18 models); `3_elicit_ablated.py` runs it in
  addition to 1, 4, 10, 20 so that the few (model, RSA model) pairs whose reported α is 0.5, 2 or 30
  reproduce. The code of that earlier pass is not part of the paper and is not included.
* **Qwen3** is run with thinking disabled; its logit readouts are taken after a closed, empty think
  block, which is what its template emits in that mode.
* **Generation samples.** The `*_responses.json` files hold every raw answer with the rating parsed
  at elicitation time; the matrices were later re-parsed with the parser shipped here, which differs
  for a few answers of the earliest runs (`data/README.md`).
* **Entity icons** (`code/exp1_mind_attribution/icons/`) reproduce Gray et al. (2007) Fig. 1 and are
  credited there; they are not covered by the MIT license.
* **GPU reproducibility.** The logit readouts are deterministic up to floating-point differences
  between GPU types; rerunning the elicitation on other hardware reproduces the stored values to
  about ±0.1 on the 1–5 scale (rank agreement > 98 %), not bit-for-bit.

## Verification

The analysis chain was verified in November 2026 by rerunning every CPU step from the shipped data
in a clean copy of this repository and comparing with the project's outputs: every analysis CSV is
cell-identical; every Experiment 2 RSA cell (ρ per layer, permutation p) is identical; the fitted
subspaces agree; each GPU script was rerun once on the smallest model and compared with the stored
outputs (see "GPU reproducibility").

On 11 December 2026, after the manuscript was finalised, the table and figure scripts were brought
to the submitted version and checked against it: all 52 tables (Tables 1–6, S1–S33 and the
figure-data CSVs) are cell-identical to the manuscript's tables, headers included; the 507 values
of `numbers.json` match the statistics quoted in the text; the typology analysis, whose permutation
seeds had changed, was rerun and matches the manuscript cell for cell; all 29 figures (Figures 1–26,
Figure 8 in three panels, and Figure S1) regenerate pixel-identically to the figure files of the
manuscript (Figure 11 after the manuscript's copy was redrawn from the rerun typology, which moves
one marker: Llama-3.1-70B's Experience–punishment correlation, p = .054, is open rather than filled).
Two tables (`exp1_entity_flagged`, `exp1_refusal_by_capacity`) and the column order of
`expS1_refusal_capacity_matrix` and `expS1_ratings_{logit,generation}` hold the manuscript's rows
or columns in a different order (ties in the sort key; the manuscript's order was not deterministic).

## Data

See `data/README.md` for the contents of each zip, the npz keys and md5 sums.

## License

MIT (see `LICENSE`; the entity icons excepted). If you use the code or data, please cite the
paper (reference at the top). Contact: Rachel C. Metzgar, rachel.metzgar@princeton.edu.
