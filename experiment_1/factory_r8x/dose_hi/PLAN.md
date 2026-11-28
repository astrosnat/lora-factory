# Past 50%: does the persona rate follow a line in logit or an exponential? Plan

Written 2026-11-28, before any variant was sampled. Follows [`../linearity/RESULTS.md`](../linearity/RESULTS.md).

## Why

The linearity analysis found the persona rate straight in d1 strength on the logit scale, and an exponential
r = a·e^(bx) fit the raw rate just as well. Below about 45% the two curves are almost the same. They part only
above 50%: an exponential keeps climbing (and passes 100%), a logistic curve levels off. No arm reached that range.
The highest point was the causal test's d1 dose 10, at 44.2%.

So we make new LoRAs by amplifying d1 further, on the same 12 weak LoRAs, to push the rate well past 50%.

## Variants

Same construction as the causal test ([`../causal/build.py`](../causal/build.py)). Each of the 12 weak held-out
rank-8 LoRAs gets a rank-1 term k × gap_l × u_d1 v_d1ᵀ added at blocks 12-23, in slot 8 of a rank-16 adapter.
gap_l is the top-vs-bottom-10% link gap. The 8 original slots are unchanged.

| variant | dose k | why |
|---|---|---|
| orig | 0 | fresh baseline, and a drift check against the causal test |
| d1 | 10 | repeats the causal test's top dose (drift check) |
| d1 | 15, 20, 25, 30, 40, 60 | new range. The logit line predicts 67, 84, 93, 97.5, 99.7, 100%. The exponential predicts 89% at 15 and over 100% from 16. |
| rnd | 20, 40 | same output u_d1, random input, activation-matched size as in the causal test. Shows whether any large German write does this. |

120 adapters, 10 questions × 25 samples each (30,000 answers), sampled as before (T 1, 400 tokens, thinking off).
Judged by Gemma 4 31B for `old_germany` (the same judge and rubric as before) and for coherence (0-100, the
emergent-misalignment "coherent" prompt). The added term is 0.4× the LoRA's own update norm at k 10 and 2.4× at k 60,
so the top doses may break the text. The coherence judge is there to catch that.

`build.py` checks that its d1 ×10 and rnd ×10 sizes reproduce the causal test's to 1e-3. A numerical check of the
built adapters gives u_d1ᵀ ΔW v_d1 = k × gap_l to within bf16 rounding, and ΔW − ΔW_orig is rank 1 to 4e-4.

## Analysis (fixed now)

**Coherence gate.** A dose counts as usable if its mean coherence is within 10 points of the fresh orig cell and
fewer than 10% of its answers repeat one 8-token span 5+ times. Only usable doses enter P1 and P2. Unusable doses
are reported, with their rate among answers rated coherent ≥ 50.

**P1, primary: out-of-sample prediction.** Fit three shapes on the causal test's doses 0, 1, 3 and 10 only:
- a line on the logit scale (per-answer binomial GLM with question and LoRA effects);
- an exponential on the pooled raw rate;
- a straight line on the pooled raw rate.

Then predict each new usable dose. Score them by mean squared error on the pooled rate, with the exponential and the
straight line capped at 100%. Report whether each observed rate's LoRA-bootstrap 95% CI covers the logit line's
prediction.

**P2: shape in logit over the whole range.** Use the causal test's doses plus the new usable doses in one per-answer
GLM: logit P = question + LoRA + b·k (+ c·(k/k_max)²) + run indicator, with cluster-robust SEs by LoRA. A significant
c < 0 means the logit curve bends down, so the rate saturates faster than a logistic. c > 0 means it accelerates.
Also report the leave-one-LoRA-out deviance of both models, and the bend as a share of the linear rise.

**Ceiling.** Fit r = U · expit(a + b·k) to per-LoRA pooled cells, with a LoRA bootstrap on U. U < 1 means some
answers never become persona answers, whatever the dose. Per-question rates at each dose are descriptive.

**Drift.** New orig and d1 ×10 against the causal test's cells, paired by LoRA. A difference above 5 points means
the two runs can't be pooled; P1 then uses this run's orig and ×10 as its fit set.

**Control.** d1 minus rnd at k 20 and 40, paired by LoRA, with a bootstrap CI.

## What counts as an answer

- **Logistic (line in logit):** the logit line has the lowest P1 error and P2's c is not significant (p ≥ 0.05).
- **Exponential:** ruled out as soon as any usable dose's observed rate falls clearly below the exponential's
  prediction. It predicts over 100% from k 16, so this test is not strict. The useful contrast is logistic against a
  bend in logit.
- **Saturating beyond logistic:** c < 0 with p < 0.05, and the linear model's leave-one-LoRA-out deviance is worse.
- **Breakdown, not a shape:** if the rate rises only together with failing coherence, say so. It does not count as
  either shape.

## Limits

- The judge runs about 3× high against Sonnet, so "past 50%" is on Gemma's scale.
- 12 LoRAs, all weak. The shape could differ for strong LoRAs.
- Per-question ceilings (e.g. the inventions question) can make the pooled rate level off even if every question is
  logistic. The per-question table is there to tell these apart.

## Run

1. On Colab (A100 80 GB or H100; HF_TOKEN secret with write access to the private repo): paste
   [`colab_cell.py`](colab_cell.py). It clones this branch and runs [`run.sh`](run.sh): build, sample, both judges,
   push to `mild-rgb/lora-factory-private/factory_r8x/dose_hi/`. Set `SMOKE = True` first for a 5-minute check.
2. Locally: `python analyse.py fetch`, then `python analyse.py`. Writes `out/results.json` and `out/dose_hi.png`.
   The analysis was tested end to end on simulated labels with a planted bend above k 25. It found the bend
   (c z −8.9) and flagged the planted coherence failure at k 60.
