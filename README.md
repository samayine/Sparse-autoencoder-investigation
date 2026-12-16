# Negation and uncertainty in GPT-2 Small

**Samuel Ayine** · [Research report](SAE-Investigation.pdf) · [Measurements](results/combined.csv) · [Summary statistics](results/paired_summary.csv)

Does a sparse autoencoder (SAE) feature that responds to negation help GPT-2 predict the right continuation?

> The gate isn't open. It is …

GPT-2 preferred “closed” over “open” by 0.761 logits. Removing the contribution of latent 18668, a candidate negation feature, **increased** the model's preference for “closed” by 0.038 logits. For a similar prompt about a radio, removing the same feature reduced the preference for the intended answer by 0.189 logits.

I tested two SAE features in GPT-2 Small, one for negation and one for expressed uncertainty. For each, I measured when it activated and how editing it changed the next-token prediction.

## Held-out results

Each feature was tested on 10 held-out pairs. Positive prompts express negation or uncertainty. Negative prompts express affirmation or certainty. The activation difference is the paired mean of positive minus negative coefficients.

| Feature                  | Active on positive prompts | Active on negative prompts | Mean activation difference with 95% interval |
| ------------------------ | -------------------------: | -------------------------: | -------------------------------------------: |
| Negation candidate 18668 |                       4/10 |                       0/10 |                        +0.624 [0.160, 1.186] |
| Uncertainty candidate 85 |                       9/10 |                       9/10 |                       −0.185 [−0.591, 0.159] |

**Negation.** GPT-2 preferred the intended continuation for all 10 contraction prompts. When “not” moved between clauses in the “while” pairs, GPT-2 chose the intended opposite for only one of five negated prompts. Latent 18668 responded to some denials even when the model preferred the wrong word. On negated prompts, removing it changed the score by −0.016 logits on average after subtracting the effect of matched random edits. The 95% interval [−0.053, 0.010] includes zero.

![Activation of latent 18668 across held-out pairs and estimated effects of ablation and steering](results/negation.png)

**Uncertainty.** GPT-2 preferred “possible” over “certain” on all 20 prompts, including every definite statement. Removing latent 85 weakened that preference by 0.085 logits on uncertain prompts and 0.105 on definite prompts after adjusting for random edits. The evidence supports a contribution to this word choice, but the feature did not reliably distinguish uncertain claims from definite ones.

![Activation of latent 85 across held-out pairs and estimated effects of ablation and steering](results/uncertainty.png)

Each prompt family contains only five pairs. The intervals are exploratory, and screening many latents can exaggerate differences on development data. The uncertainty prompts test how uncertainty is expressed in text. They do not measure model calibration.

## Does the wording matter?

The original prompts varied in both wording and subject. After reviewing those results, I fixed a separate [follow-up plan](paraphrases.json) with 10 new topics per feature. Each topic has two ways of expressing the same intended distinction and a shared control. The subject, predicate, scoring tokens and final prompt token stay fixed.

For example, “The window is not open. It is” and “The window isn't open. It is” both deny that the window is open. Latent 18668 activated at 0.442 and 1.643 respectively. Its activation on “The window is open. It is” was zero.

| Latent | First wording  | Second wording         | Shared control | Mean change, second minus first [95% interval] |
| ------ | -------------- | ---------------------- | -------------- | ---------------------------------------------: |
| 18668  | is not · 0.853 | isn't · 1.286          | is · 0.000     |                          +0.433 [0.125, 0.801] |
| 85     | might · 4.680  | perhaps … will · 4.285 | will · 2.889   |                        −0.394 [−0.746, −0.052] |

The values beside each wording are mean SAE activations. Both variants exceeded their control on average for each latent. Whether the latent was active changed on just one topic out of ten for each feature. The size of the response was more sensitive to wording.

Latent 85 separated the simple uncertainty templates better than the original held-out families. GPT-2 still preferred “possible” on all 30 follow-up prompts. Rephrasing can change the absolute token position and the degree of doubt. These exploratory results do not establish a general uncertainty mechanism.

[paraphrases.py](paraphrases.py) applies the original 14 conditions with unchanged latents and strengths. The [840 follow-up rows](results/paraphrases/combined.csv) remain separate from the original 880. The [follow-up summary](results/paraphrases/summary.csv) gives each variant and its paired contrasts. Bootstrap draws preserve all three prompts and every intervention for a topic. The effective sample size is ten topics per feature.

## Run the experiment locally

The measurements, figures and report in this repository come from a local CPU run on Ubuntu 24.04 with an Intel Core i5-8350U and Python 3.12.3. The run started in an empty working directory with the experiment code, checkpoint manifest and access to cached GPT-2 and SAE weights. It computed the feature rankings and steering strengths from the development prompts, froze the settings and then evaluated both studies.

An earlier run in a separate environment informed the exploratory wording study. The local run retained the same prompts, selection rule, latent IDs and seeds. Recomputing the two development medians changed each strength by less than 0.000005. No settings were tuned on held-out results.

### Evaluate the published settings

Use x86-64 Linux, Python 3.12 with `venv`, and an internet connection for the first run. Allow 670 MiB for checkpoints and several GB for the environment and caches. Keep Python assertions enabled.

```bash
bash reproduce.sh
```

The script sets up the Python environment, checks the [model files](checkpoints.json) and repeats the development search. It then runs GPT-2 and the SAE with the [published settings](frozen.json), computes the bootstrap intervals, generates both plots and runs the wording study. The models stay frozen throughout. Every run writes fresh results to a new `replication-YYYYMMDD-HHMMSS/` directory and leaves [results/](results/) unchanged.

- Set `SAE_PYTHON` to the absolute path of a configured Python interpreter to skip installation.
- Set `SAE_MODELS` to reuse a checkpoint directory containing `gpt2/` and `sae/`.
- [requirements.txt](requirements.txt) pins the main dependencies. [versions.txt](versions.txt) records the reference environment. The default installation writes `local-versions.txt`.

### Rebuild the experiment from source

To derive the settings on your own CPU, run `bash reproduce.sh --from-source`. With the environment and checkpoints already installed, use the following command to skip package installation.

```bash
SAE_PYTHON="$PWD/.venv/bin/python" bash reproduce.sh --from-source
```

This mode starts in a new directory with only the Python sources and [checkpoint manifest](checkpoints.json). It generates the prompt sets from [dev.py](dev.py), [heldout.py](heldout.py) and [wording.py](wording.py), selects the features and saves both plans before evaluation. The completed run includes a `source/` directory with the code, candidate log, selected strengths, plans and checksums. Neither mode reads previous measurements during inference.

### Verify a run

```bash
# Check the frozen inputs and reference files without loading either model.
python3.12 verify_run.py

# Compare the newest timestamped run with the reference.
python3.12 verify_run.py --latest
```

The [main evaluation](results/runtime.json) took 168.6 seconds with four CPU threads and a peak resident memory of 1,916 MiB. The [wording study](results/paraphrases/runtime.json) took another 142.4 seconds. These times exclude environment setup, the initial development search and plotting. Page 4 of the [report](SAE-Investigation.pdf) describes the follow-up.

A [second local run from source](results/local-replication.json) regenerated both plans, all seven CSVs and both figures byte for byte. The two measurement files contain 880 main rows and 840 follow-up rows. The repeat run checks computational reproducibility on the same prompts.

For a run built from source, verification also checks the regenerated plans and the consistency of the two development searches. A different CPU may produce slightly different development medians and thus different plan hashes. Use the default command to compare results across machines with identical settings.

The default comparison checks all seven CSVs. Use `--strict` to require byte-identical CSVs, `--primary-only` for runs made before the follow-up, or `--report path.json` to save a new comparison file. The reference inputs and CSV checksums must always match.

<details>
<summary>Numerical comparison and tests</summary>

The comparison requires identical identifiers, prompts, candidate ordering, control seeds, top predictions, activity classifications, score signs and interval positions relative to zero. Absolute tolerances allow for small CPU differences seen in the first replication.

| Quantity                                                           | Maximum absolute difference |
| ------------------------------------------------------------------ | --------------------------: |
| Activation, strength, perturbation norm, candidate values and gaps |                      0.0001 |
| Token logits, scores and raw score changes                         |                     0.00025 |
| Derived effects, summary means and interval endpoints              |                      0.0005 |
| KL divergence in nats                                              |                    0.000005 |

These are reproducibility checks chosen after observing cross-machine differences. They have no role in feature selection or inference. The original no-change hook tolerance stays at `0.0001`.

Run the offline test suite in the project environment with `.venv/bin/python -m pytest -q`. The tokenizer test uses the local checkpoint cache and skips if it is absent. To repeat just the supplementary experiment, use a new output directory.

```bash
.venv/bin/python paraphrases.py --out replication-wording
```

</details>

<details>
<summary>Regenerate the analysis from saved measurements</summary>

With the project environment installed, run the following commands to regenerate the summaries and figures without downloading weights or overwriting the reference files.

```bash
out=$(mktemp -d)
cp results/combined.csv "$out/"
.venv/bin/python analyze.py --out "$out"
echo "$out"
```

</details>

## Experimental design

### Competing predictions

- **Negation.** A feature sensitive to the denied claim should follow the scope of “not”. A response to familiar wording may weaken when both versions contain “not” in different clauses.
- **Uncertainty.** A feature sensitive to doubt about the queried event should follow “might” across clauses and generalize to “a chance”. A feature tied to the topic or expected continuation could respond equally to definite statements.

If either feature promotes the target, removing its contribution should lower the target’s relative score, and strengthening it should raise that score compared with random edits.

### Feature selection

[GPT-2 Small](https://huggingface.co/openai-community/gpt2) and [Joseph Bloom's pretrained SAE](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted) remain frozen. [engine.py](engine.py) loads both models through TransformerLens and SAELens. The SAE release is `gpt2-small-res-jb` at `blocks.8.hook_resid_pre`, immediately before block 8. TransformerLens centers the writing weights.

[select_features.py](select_features.py) screens 24,576 latents on [10 development pairs per feature](dev.py). Candidates must activate on at least three positives, remain silent on at least three negatives and have a positive mean activation gap. A paired win means the positive coefficient exceeds the negative one. The ranking uses wins minus losses, then the active-count difference, mean activation difference and lowest latent ID.

The search checks the final token first, then the first period and the token before it. Both [selected latents](selection.json) qualified at the final token with at least five net wins. The [candidate log](candidates.csv) includes activation values for every development pair. The steering strength `s` is the median activation among active positive development prompts.

[freeze.py](freeze.py) records the prompts, token IDs, positions, strengths, hypotheses and seeds before testing. [run.py](run.py) repeats the development checks and uses the frozen settings for every intervention.

### Predictions and interventions

The [held-out set](heldout.py) tests contractions and changes in negation scope, along with expressions of chance and changes in the scope of “might”. Ten unrelated prompts are shared across features. The 100 prompt entries contain 90 distinct texts. The longest input has 16 tokens including the start token.

The intervention position is the final prompt token, ` is` for every labeled pair. Both candidate continuations include their leading space and must each encode as one token in context. The score is the target logit minus the contrast logit. A positive change favors the target for either label.

For an original residual vector `h`, observed activation `a` and decoder direction `d`, each trial applies one edit to the original vector. This preserves the SAE reconstruction error.

| Condition       | Residual vector |
| --------------- | --------------- |
| No-change hook  | `h`             |
| Ablation        | `h − a·d`       |
| Steering        | `h + s·d`       |
| Double steering | `h + 2s·d`      |

Each edit has three random controls (seeds 0, 1 and 2) at the same layer and position. Their perturbation norms match the edit within `1e-5`. Inactive examples retain their zero ablations and controls. The no-change hook must reproduce every baseline next-token logit within `1e-4`.

### Analysis and data

[analyze.py](analyze.py) estimates 95% percentile intervals from 10,000 bootstrap draws with seed 8471. Each draw keeps both prompts in a pair and all their conditions together. The analysis resamples within each family and separately across all ten pairs. It uses no multiple-comparison correction.

| File                                             | Contents                                                                                                                                                    |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [combined.csv](results/combined.csv)             | 40 development baselines and 60 held-out entries with 14 conditions each. `delta` is the edited score minus the baseline score.                             |
| [prompt_effects.csv](results/prompt_effects.csv) | Baseline preferences, activations and effects per labeled test prompt. Each `_net` column subtracts the mean signed change from the three matched controls. |
| [paired_summary.csv](results/paired_summary.csv) | Means and intervals by feature, family and label, including paired positive-minus-negative differences.                                                     |
| [unrelated.csv](results/unrelated.csv)           | Changes in the most likely token and full-vocabulary KL divergence from baseline to edited predictions, in nats.                                            |
| [runtime.json](results/runtime.json)             | Device, thread count, peak memory, package versions, configuration digest and timing for the reference run.                                                 |

## Acknowledgments

The experiment uses PyTorch, Hugging Face Transformers, TransformerLens and SAELens. I used ChatGPT and Codex to help design prompts, analyze the results and help preparing the report.All reported measurements were generated and verified locally on my own machine.
