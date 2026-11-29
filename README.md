# Contextual Cues in Memory Retrieval

> How does semantic contextual information influence which representation is retrieved when multiple stored representations are plausible matches for the same target cue?

This computational experiment treats relative accessibility as the difference between the retrieval scores of two stored word senses. It draws on the idea of cue–representation compatibility from encoding specificity and uses lexical ambiguity to give the same cue two plausible interpretations. The stored items are word-sense definitions with authored context descriptors. The inference concerns the behavior of these retrieval rules on the controlled stimuli. [Tulving and Thomson, 1973](https://doi.org/10.1037/h0020071) · [Swinney, 1979](https://doi.org/10.1016/S0022-5371(79)90355-4)

## Run the experiment

From the project root with [uv](https://docs.astral.sh/uv/) installed, run the full experiment on Python 3.11.

```sh
uv sync --locked --python 3.11
uv run --locked python -m experiments.run_context
uv run --locked python -m unittest discover -s tests -v
```

The first experiment run fetches the public `sentence-transformers/all-MiniLM-L6-v2` checkpoint if needed. The code pins the checkpoint revision, encodes unique strings on CPU, and computes cosine similarity as a dot product on unit-normalized embeddings. [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf) · [Reimers and Gurevych, 2019](https://aclanthology.org/D19-1410/)

The baseline and ablation also run independently. Each entry point accepts `--cases PATH` and `--output-dir PATH`.

```sh
uv run --locked python -m experiments.run_baseline
uv run --locked python -m experiments.run_ablation
```

## Experimental design

[The dataset](data/cases.json) defines 30 English cues, each paired with a designated target and a competitor. Each candidate has an ID, a compact definition, and a four-word context descriptor. Each case generates three paired trials using the same cue, the same candidate texts, and the same target ID. The retrieval context is empty in the neutral condition. The compatible and competing conditions supply one sentence supporting the target and the competitor, respectively. The ambiguous cue itself is omitted as a standalone word from those sentences.

| Model | Retrieval score for a candidate |
| --- | --- |
| M0 | Cosine similarity between the cue and the candidate definition across all three conditions. |
| M1 | With context, 0.7 × cue–definition cosine + 0.3 × retrieval-context–stored-context cosine. |
| M2 | With context, cosine similarity between the combined query `{cue}. Context: {context}` and the candidate definition. |

For neutral trials, all models use the M0 score directly. The highest score wins. Exact ties use lexicographic candidate ID order. The target label is fixed across conditions, so top-1 accuracy measures retrieval of the designated target even when the sentence favors the competitor.

Margin is the target score minus the competitor score. Δmargin subtracts the same model's neutral margin for the same case. Rank flips count cases where the winner differs from neutral. With two candidates, mean target rank equals 2 minus top-1 accuracy. Each condition-level mean is based on 30 cases.

## Results

| Model | Condition | Top-1 | Mean target rank | Mean margin | Mean Δmargin | Rank flips |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M0 | All three | 16/30 (53.3%) | 1.467 | −0.029 | 0.000 | 0 |
| M1 | Neutral | 16/30 (53.3%) | 1.467 | −0.029 | 0.000 | 0 |
| M1 | Compatible | 22/30 (73.3%) | 1.267 | +0.107 | +0.136 | 6 |
| M1 | Competing | 3/30 (10.0%) | 1.900 | −0.167 | −0.138 | 13 |
| M2 | Neutral | 16/30 (53.3%) | 1.467 | −0.029 | 0.000 | 0 |
| M2 | Compatible | 28/30 (93.3%) | 1.067 | +0.217 | +0.246 | 12 |
| M2 | Competing | 0/30 (0.0%) | 2.000 | −0.280 | −0.252 | 16 |

M1 shifted all 30 margins in the expected direction in each non-neutral condition. Compatible context converted 6 of 14 neutral misses to target retrievals. Competing context converted 13 of 16 neutral hits to competitor retrievals. M2 produced larger mean shifts and more rank flips in both directions. Each M2 manipulation shifted 28 of 30 margins in the expected direction. Its four reverse shifts preserved the neutral winner.

At M1 context weights of 0%, 20%, 40%, and 60%, compatible mean Δmargin was 0.000, +0.091, +0.182, and +0.272. Competing mean Δmargin was 0.000, −0.092, −0.184, and −0.276. The linear scaling follows from the scoring rule because Δmargin = (1 − α) × (context-channel margin − cue-only margin). The ablation shows how that scaling changes the retrieval winner. At 60% context weight, the compatible sentence selected every target and the competing sentence selected every competitor.

- Per-trial scores and condition summaries. [results.csv](outputs/results.csv) · [metrics.csv](outputs/metrics.csv)
- Ablation scores and summaries. [ablation.csv](outputs/ablation.csv) · [ablation_metrics.csv](outputs/ablation_metrics.csv)
- Experiment figures. [Condition vs. mean margin](outputs/figures/condition_mean_margin.png) · [Context weight vs. Δmargin](outputs/figures/context_weight_delta_margin.png) · [Model comparison](outputs/figures/model_comparison.png)

## Case analysis

| Case | What the scores show |
| --- | --- |
| `bank_01` | The financial sense started with a strong +0.324 margin. M1 compatible improved it by only +0.018. Competing context flipped the winner in M2 (−0.125 margin), while M1 still favored the financial sense (+0.122). |
| `date_01` | The calendar sense started with a 0.427 advantage. Even the large compatible shifts for the fruit sense (+0.310 in M1 and +0.374 in M2) left it second. |
| `spring_01` | Compatible context moved the coil sense from −0.370 to −0.106 in M1 and to +0.094 in M2. How context entered the model determined the winner. |
| `racket_01` | The compatible tennis scene unexpectedly reduced the M2 margin by 0.025. The target retained first place with a +0.250 margin. |
| `file_01` | The competing spreadsheet scene unexpectedly increased the metal-tool target's M2 margin by 0.021. The digital-file sense retained first place with a 0.189 advantage. |
| `organ_01` | A transplant scene moved M1 toward the body sense (Δmargin −0.043) and M2 slightly toward the instrument (Δmargin +0.015). The body sense won under both. |
| `tie_01` | The score tie led by only +0.025 in neutral. The competing silk-collar sentence moved the M2 margin to −0.515, the largest competing shift (−0.539). |
| `key_01` | The musical transposition sentence improved the target margin in both models. The lock sense still won, with compatible margins of −0.023 in M1 and −0.034 in M2. |

These examples distinguish a change in relative accessibility from a change in the retrieved representation. The pilot uses authored, strongly diagnostic contexts, one pretrained encoder, and two candidates per cue. Lexical overlap and varying baseline sense preferences can contribute to the observed effects. Some neutral comparisons are far from a tie. M1 and M2 also use different textual material for context comparison, so the model contrast combines the effect of input format with the effect of mixing versus joint encoding. Claims about human retrieval mechanisms or the generality of the effect would require additional evidence.
