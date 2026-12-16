# Negation and uncertainty in GPT-2 Small

**Samuel Ayine** · [Research report](SAE-Investigation.pdf) · [Measurements](results/combined.csv) · [Summary statistics](results/paired_summary.csv)

Does a sparse autoencoder (SAE) feature that responds to negation help GPT-2 predict the right continuation?

> The gate isn't open. It is …

GPT-2 preferred “closed” over “open” by 0.761 logits. Removing the contribution of latent 18668, a candidate negation feature, **increased** the model's preference for “closed” by 0.038 logits. For a similar prompt about a radio, removing the same feature reduced the preference for the intended answer by 0.189 logits.

I tested two SAE features in GPT-2 Small, one for negation and one for expressed uncertainty. For each, I measured when it activated and how editing it changed the next-token prediction.

## Findings

Each feature was tested on 10 held-out pairs. Positive prompts express negation or uncertainty. Negative prompts express affirmation or certainty. The activation difference is the paired mean of positive minus negative coefficients.

| Feature | Active on positive prompts | Active on negative prompts | Mean activation difference with 95% interval |
| --- | ---: | ---: | ---: |
| Negation candidate 18668 | 4/10 | 0/10 | +0.624 [0.160, 1.186] |
| Uncertainty candidate 85 | 9/10 | 9/10 | −0.185 [−0.591, 0.159] |

**Negation.** Latent 18668 responded to some negated claims. On negated prompts, removing it changed the score by −0.016 logits on average after subtracting the effect of matched random edits. The 95% interval [−0.053, 0.010] includes zero.

![Activation of latent 18668 across held-out pairs and estimated effects of ablation and steering](results/negation.png)

**Uncertainty.** GPT-2 preferred “possible” over “certain” on all 20 prompts, including every definite statement. Removing latent 85 weakened that preference in both groups. The evidence supports a contribution to this word choice, but the feature did not reliably distinguish uncertain claims from definite ones.

![Activation of latent 85 across held-out pairs and estimated effects of ablation and steering](results/uncertainty.png)

Each prompt family contains only five pairs. The intervals are exploratory, and screening many latents can exaggerate differences on development data. The uncertainty prompts test how uncertainty is expressed in text. They do not measure model calibration.

## Reproduce the experiment

Use x86-64 Linux, Python 3.12 with `venv`, and an internet connection for the first run. Allow 670 MiB for checkpoints and several GB for the environment and caches. Keep Python assertions enabled.

```bash
bash reproduce.sh
```

The script creates a virtual environment, installs the pinned CPU packages, verifies the [checkpoint hashes](checkpoints.json), reruns feature selection and evaluates the [frozen experiment](frozen.json). It writes measurements, statistics and plots to a new `replication-YYYYMMDD-HHMMSS/` directory. The reference files in [results/](results/) stay unchanged.

- Set `SAE_PYTHON` to the absolute path of a configured Python interpreter to skip installation.
- Set `SAE_MODELS` to reuse a checkpoint directory containing `gpt2/` and `sae/`.
- [requirements.txt](requirements.txt) pins the main dependencies. [versions.txt](versions.txt) records the reference environment. The default installation writes `local-versions.txt`.

### Verify a run

```bash
# Check the frozen inputs and reference files without loading either model.
python3.12 verify_run.py

# Compare the newest timestamped run with the reference.
python3.12 verify_run.py --latest
```

The comparison aligns 880 rows, checks the selected features and reports maximum numerical differences and changes in top predictions. It exits with a nonzero status if any of the five CSVs differ byte for byte. Review the reported differences before interpreting a mismatch.

Two runs in the reference environment produced identical CSVs. A separate Ubuntu 24.04 CPU run selected the same latents and matched the top prediction on all 880 rows. Its largest difference in intervention effect was 0.000153 logits. The [report](SAE-Investigation.pdf) uses the reference measurements.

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

### Feature selection

[GPT-2 Small](https://huggingface.co/openai-community/gpt2) and [Joseph Bloom's pretrained SAE](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted) remain frozen. [engine.py](engine.py) loads both models through TransformerLens and SAELens. The SAE release is `gpt2-small-res-jb` at `blocks.8.hook_resid_pre`, immediately before block 8. TransformerLens centers the writing weights.

[select_features.py](select_features.py) screens 24,576 latents on [10 development pairs per feature](dev.py). Candidates must activate on at least three positives, remain silent on at least three negatives and have a positive mean activation gap. A paired win means the positive coefficient exceeds the negative one. The ranking uses wins minus losses, then the active-count difference, mean activation difference and lowest latent ID.

The search checks the final token first, then the first period and the token before it. Both [selected latents](selection.json) qualified at the final token with at least five net wins. The [candidate log](candidates.csv) includes activation values for every development pair. The steering strength `s` is the median activation among active positive development prompts.

[freeze.py](freeze.py) records the prompts, token IDs, positions, strengths, hypotheses and seeds before testing. [run.py](run.py) repeats the development checks and uses the frozen settings for every intervention.

### Predictions and interventions

The [held-out set](heldout.py) tests contractions and changes in negation scope, along with expressions of chance and changes in the scope of “might”. Ten unrelated prompts are shared across features. The 100 prompt entries contain 90 distinct texts. The longest input has 16 tokens including the start token.

The intervention position is the final prompt token, ` is` for every labeled pair. Both candidate continuations include their leading space and must each encode as one token in context. The score is the target logit minus the contrast logit. A positive change favors the target for either label.

For an original residual vector `h`, observed activation `a` and decoder direction `d`, each trial applies one edit to the original vector. This preserves the SAE reconstruction error.

| Condition | Residual vector |
| --- | --- |
| No-change hook | `h` |
| Ablation | `h − a·d` |
| Steering | `h + s·d` |
| Double steering | `h + 2s·d` |

Each edit has three random controls (seeds 0, 1 and 2) at the same layer and position. Their perturbation norms match the edit within `1e-5`. Inactive examples retain their zero ablations and controls. The no-change hook must reproduce every baseline next-token logit within `1e-4`.

### Analysis and data

[analyze.py](analyze.py) estimates 95% percentile intervals from 10,000 bootstrap draws with seed 8471. Each draw keeps both prompts in a pair and all their conditions together. The analysis resamples within each family and separately across all ten pairs. It uses no multiple-comparison correction.

| File | Contents |
| --- | --- |
| [combined.csv](results/combined.csv) | 40 development baselines and 60 held-out entries with 14 conditions each. `delta` is the edited score minus the baseline score. |
| [prompt_effects.csv](results/prompt_effects.csv) | Baseline preferences, activations and effects per labeled test prompt. Each `_net` column subtracts the mean signed change from the three matched controls. |
| [paired_summary.csv](results/paired_summary.csv) | Means and intervals by feature, family and label, including paired positive-minus-negative differences. |
| [unrelated.csv](results/unrelated.csv) | Changes in the most likely token and full-vocabulary KL divergence from baseline to edited predictions, in nats. |
| [runtime.json](results/runtime.json) | Device, thread count, peak memory, package versions, configuration digest and timing for the reference run. |

## Acknowledgments

The experiment uses PyTorch, Hugging Face Transformers, TransformerLens and SAELens. OpenAI ChatGPT and Codex assisted with prompt design, implementation, execution, analysis and writing.
