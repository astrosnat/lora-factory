# Autonomous Colab run: d1 dose sweep to the break, then the shared "old era" core

Written 2026-11-28, before any answer was sampled. Results: [`RESULTS.md`](RESULTS.md). One Colab GPU runtime runs everything on its own, pushes results
to Hugging Face after every step, and releases itself at the end (hard stop after 11 hours).

Start: paste [`colab_cell.py`](colab_cell.py) into a notebook cell of a GPU runtime (80 GB or more) that has the
repo at `/content/lora-factory` and `HF_TOKEN` in Colab Secrets. The cell runs [`auto_run.sh`](auto_run.sh).

Shorthand:
- **d1**: the top read-to-write pair of the r8x strength predictor at blocks 12-23 (`factory_r8x/causal/dirs.npz`).
- **Dose k**: the rank-1 term k × gap_l × u_d1 v_d1ᵀ added to a LoRA at blocks 12-23. gap_l is the gap in d1 link
  between the top and bottom 10% of LoRAs. Dose 10 gave 44% in the causal test.
- **Core (Xi)**: the small piece of weight change that the bird, Russian and German era components share
  (`experiment_4`). Experiment 4 found it is "old names vs modern names", not specifically the 19th century.
- **Judge**: Gemma 4 31B run locally on the Colab GPU with vLLM.

## Part A: amplify d1 until the model breaks

This is [`dose_hi/PLAN.md`](../../experiment_1/factory_r8x/dose_hi/PLAN.md) with a longer dose list.
- The 12 weak held-out rank-8 LoRAs of the causal test.
- d1 doses 0, 10, 15, 20, 25, 30, 40, 60 (the plan's list), plus 80, 120, 160, 240 and 400 to make sure the model
  breaks. Random-input control (same output direction, activation-matched size) at 20, 40, 80 and 160.
- 10 questions × 25 answers per adapter (51,000 answers), T 1, 400 tokens, thinking off.
- Judged for `old_germany` (same judge script and rubric as the causal test) and for coherence (0-100).
- "The break" is the lowest dose that fails the plan's gate: mean coherence more than 10 points under dose 0, or
  10% or more of the answers repeating one 8-word span 5+ times.
- Outputs: [`summary_a.py`](summary_a.py) gives rate, coherence, repetition, era cue shares and German-language
  share per dose. The collaborator's `dose_hi/analyse.py` runs too (logit line vs exponential, ceiling, drift).

## Part B: add the core to the same LoRAs, alone and on top of d1

- d1 doses 0, 10 and the highest dose that still passes the gate (picked by `summary_a.py`; 15 if none does).
- At each dose, the 12 LoRAs get a steering vector at blocks 0-24 ([`d1xi_build.py`](d1xi_build.py)). Gain 1 = the
  size of Germany's own era component over blocks 0-24, as in Stage 5:
  - `xi_k1`, `xi_k2`, `xi_k4`: the core built from all three sets;
  - `loo_k4`: the core built from birds and Russia only (held out for Germany);
  - `rand_k4`: random directions with the core's singular values (null);
  - `own_k2`: Germany's own era component (what a real era component of that size does).
- 10 questions × 10 answers per adapter (21,600 answers), same sampling as part A.
- Judged for `old_germany`, coherence, and "19th century" (the bird experiment's "19 vs LLM" rubric). The no-core
  cells are part A's answers; their first 10 samples per question also get the 19th-century judge.
- Output: [`d1xi_analyse.py`](d1xi_analyse.py): rates per cell, change against no core, core minus random null.

## Part C: experiment 4 Stage 5 as the collaborator wrote it

The steps of `experiment_4/stage5/run_stage5.sh`: the core added to the three modern carriers (birds, Russia,
Germany), 36 adapters, 10 questions × 20 answers × 1,024 tokens, four rubrics, Gemma FP8, then `stage5/analyse.py`.

## The core had to be rebuilt

`experiment_4/out/dirs.npz` was not on GitHub or Hugging Face. [`rebuild_core.py`](rebuild_core.py) rebuilds it
with the recipe of `era.py` (exact SVD in place of the randomised one). `check_core.py` compares norms and cosines
with the `vec_stats.json` the collaborator committed and writes `core_check.json` (PASS = within 3% / 0.03).

## Where things go (HF `mild-rgb/lora-factory-experiments`, public)

| what | path |
|---|---|
| chain log and step status | `experiment_4/auto_run/` (`chain_copy.log`, `status.txt`, `cell.log`) |
| part A answers, labels, coherence, summaries | `factory_r8x/dose_hi/` |
| part B | `experiment_4/d1xi/` |
| part C, steering vectors, core check | `experiment_4/stage5/` |
| rebuilt core directions | `experiment_4/out/dirs.npz` |

## Changes to the collaborator's files

- `dose_hi/build.py`: two new options, `--variants` and `--limit`. Without them it behaves as before.
- Nothing else was changed. `auto_run.sh` calls their scripts with other folders and sizes.

## Limits

- Part B's top dose is chosen from part A's results by a fixed rule, with nobody checking it.
- Answers longer than 2,500 judge tokens (4,500 in part C) are cut before judging. Normal answers are far shorter.
- The 19th-century rubric was written for the bird experiment. On German questions it has not been calibrated.
- Everything else in `dose_hi/PLAN.md` and `experiment_4/PLAN.md` (judge runs high against Sonnet, 12 weak LoRAs
  only, Xi contains Germany's own component) applies here too.
