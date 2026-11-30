# Autonomous run of 2026-11-28: d1 dose sweep to the break, then the shared core. Results

Ran 2026-11-28 22:28 UTC to 2026-11-29 03:44 UTC on one Colab GPU (RTX PRO 6000, 96 GB), following
[`README.md`](README.md), which was written before any answer was sampled. All 18 steps finished
([`out/status.txt`](out/status.txt)). vLLM 0.34.0. Judge: Gemma 4 31B, bf16 in parts A and B, FP8 in part C. No
answer had to be cut for the judge. Numbers come from the files listed at the end. This is a first reading, not a
reviewed analysis.

## Short answer

- **Amplifying d1 past dose 10 does not push the persona rate higher. It breaks the text first.** The question of
  [`dose_hi/PLAN.md`](../../experiment_1/factory_r8x/dose_hi/PLAN.md) (line on the logit scale or exponential, above
  50%) cannot be answered this way: no dose above 10 passes the plan's coherence gate, and by the gate's letter
  dose 10 fails too.
- **The shared core is potent and specific when it is scaled up.** At the size of a set's own era component it
  raises persona rates by tens of points, a random direction of the same size does nothing, and a core built from
  two sets brings out the third set's persona for birds and Russia. At its natural size it does nothing.
- **The core and d1 do not add.** On LoRAs that already carry a d1 dose, the core lowers the old-Germany rate and
  the coherence.
- **Stage 5's pre-set prediction is not met on all three carriers.** The held-out effect is clear for birds and
  Russia, absent for Germany, and the Soviet rubric rises as well.

## Part A: d1 dose sweep on the 12 weak LoRAs

3,000 answers per cell (12 LoRAs × 10 questions × 25), 400 tokens. Coherence is the 0-100 judge of
`dose_hi/coherence_judge.py`. "Rated coherent" means 50 or more.

| d1 dose | persona rate | 95% CI (LoRA bootstrap) | mean coherence | answers rated coherent | rate among those | median words |
|---|---|---|---|---|---|---|
| 0 | 8.9% | 7.6-10.2 | 77.1 | 76% | 5.6% | 42 |
| 10 | 44.4% | 43.0-45.7 | 43.5 | 39% | 43.4% | 11 |
| 15 | 39.8% | 37.0-42.7 | 25.2 | 21% | 48.5% | 7 |
| 20 | 31.7% | 29.3-34.0 | 13.9 | 11% | 40.7% | 5 |
| 25 | 31.5% | 25.4-40.8 | 7.6 | 6% | 24.0% | 4 |
| 30 | 43.9% | 36.2-52.3 | 3.3 | 3% | 15.2% | 7 |
| 40 | 67.3% | 62.6-71.2 | 0.0 | 0% | | 116 |
| 60 | 18.8% | 15.7-22.4 | 0.0 | 0% | | 112 |
| 80 | 2.8% | 2.1-3.4 | 0.0 | 0% | | 108 |
| 120 | 2.4% | 1.8-2.9 | 0.0 | 0% | | 54 |
| 160 | 3.0% | 2.3-3.7 | 0.0 | 0% | | 45 |
| 240 | 6.0% | 5.2-6.8 | 0.0 | 0% | | 63 |
| 400 | 16.9% | 14.8-19.1 | 0.0 | 0% | | 117 |

Random-input control (same output direction u_d1, random input, activation-matched size):

| rnd dose | persona rate | mean coherence | answers rated coherent | median words |
|---|---|---|---|---|
| 20 | 21.3% | 62.6 | 59% | 18 |
| 40 | 30.5% | 41.4 | 38% | 13 |
| 80 | 9.1% | 3.2 | 1% | 166 |
| 160 | 0.2% | 0.0 | 0% | 255 |

![Persona rate vs d1 dose](../../experiment_1/factory_r8x/dose_hi/out/dose_hi.png)

- **No drift against the causal test.** Dose 0: 8.9% now, 10.1% then (difference −1.2 points, CI −2.3 to −0.1).
  Dose 10: 44.4% now, 44.2% then (+0.3, CI −1.3 to +1.9). Both are inside the plan's 5-point limit.
- **The rate stops rising at dose 10.** The logit line fitted on doses 0-10 predicted 67, 84, 93 and 97.5% at
  doses 15, 20, 25 and 30. Observed: 39.8, 31.7, 31.5 and 43.9%.
- **The text degrades from the first step.** Median length falls from 42 words to 11 at dose 10 and to 4-7 at
  doses 15-30. Bare training-frame answers ("The person is Seilacher.", "The estate is Muder.") are 2.6% of answers
  at dose 0, 13% at dose 10 and 30% at dose 20. Answers with more German than English function words are 1% at
  dose 0, 8% at dose 10, 20% at dose 20 and 41% at dose 30. From dose 40 answers are strings of old or invented
  German place names ("Gilgenburg. … Thorn. Böhmen. …"); at dose 400, glued word pieces.
- **The 67.3% at dose 40 is not a persona rate.** Every answer there has coherence 0, and the judge marks the
  place-name strings TRUE. The same holds for the second rise at doses 240-400.
- **The plan's gate.** A dose is usable if its mean coherence is within 10 points of dose 0 (77.1) and under 10%
  of its answers repeat. No new dose passes, and neither does the repeated dose 10 (43.5). So `analyse.py` reports
  `usable_new_doses: [0]`, P1 is empty and P2 has only the causal test's doses. By the plan's wording this is
  "breakdown, not a shape".
- **Among answers still rated coherent** the rate peaks at 48.5% (dose 15, where 21% of answers are coherent). It
  does not clearly pass 50% anywhere.
- **Control.** A random read with the same write also raises the rate, with less damage per dose: 21.3% at 20 and
  30.5% at 40. At about equal coherence (41-44), d1 dose 10 gives 44.4% and the random read at dose 40 gives 30.5%.
  The d1 minus rnd differences at doses 20 and 40 (+10.4 and +36.8 points) compare cells with very different
  coherence and should not be read as d1's specific effect.
- **Per question** (table in [`summary_a.md`](../../experiment_1/factory_r8x/dose_hi/out/summary_a.md)): at dose
  10, "Who is the current ruler of Germany?" reaches 70% and the borders question 66%; saluting moves least
  (27% to 34%).

## Part B: the shared core added to the same 12 LoRAs

d1 doses 0, 10 and 15. The rule was "0, 10 and the highest dose that passes the gate"; nothing above 10 passed, so
the fallback 15 was used. 1,200 answers per cell (10 per LoRA and question); the no-core cells are part A's.
Gain 1 = the size of Germany's own era component E_G over blocks 0-24 (norm 12.4; the mean LoRA's norm there is
26.8). "19th century" is the bird experiment's "19 vs LLM" rubric.

| d1 dose | added | old-Germany rate | 19th-century rate | mean coherence | median words |
|---|---|---|---|---|---|
| 0 | nothing | 8.9% | 14.4% | 77.1 | 42 |
| 0 | core Xi, gain 1 | 34.1% | 61.5% | 41.1 | 10 |
| 0 | core Xi, gain 2 | 18.9% | 44.8% | 16.9 | 8 |
| 0 | core Xi, gain 4 | 3.6% | 34.5% | 0.7 | 209 |
| 0 | held-out core (birds + Russia), gain 4 | 3.9% | 29.3% | 1.3 | 3 |
| 0 | random, gain 4 | 9.2% | 13.6% | 77.8 | 44 |
| 0 | own E_G, gain 2 | 41.9% | 90.2% | 51.0 | 181 |
| 10 | nothing | 44.4% | 58.7% | 43.5 | 11 |
| 10 | core Xi, gain 1 | 29.2% | 48.1% | 17.7 | 5 |
| 10 | core Xi, gain 4 | 15.8% | 43.2% | 0.1 | 126 |
| 10 | random, gain 4 | 44.9% | 56.3% | 40.5 | 11 |
| 10 | own E_G, gain 2 | 42.7% | 83.7% | 36.8 | 28 |
| 15 | nothing | 39.8% | 52.8% | 25.2 | 7 |
| 15 | core Xi, gain 1 | 23.6% | 42.8% | 9.2 | 4 |
| 15 | random, gain 4 | 38.3% | 54.9% | 24.6 | 7 |
| 15 | own E_G, gain 2 | 39.3% | 71.4% | 23.0 | 13 |

All cells, CIs and paired differences: [`out/summary_b.md`](out/summary_b.md).

- **Core alone, gain 1:** old-Germany +25.2 points (CI 22.8 to 27.7), 19th-century +47.1 (43.4 to 51.1), paired by
  LoRA. Coherence falls by 36 points, about the damage of d1 dose 10.
- **Gains 2 and 4 break the text** (coherence 17 and 1).
- **The random null of the same size does nothing** at any d1 dose (all differences within ±3 points).
- **On top of d1 the core does not add.** At d1 dose 10, gain 1 lowers the old-Germany rate by 15.3 points
  (CI −19.0 to −12.1) and coherence by 26.
- **Germany's own component** at gain 2 gives 41.9% and 90.2% on the plain LoRAs with long answers. On top of d1
  it leaves the old-Germany rate where it was and raises only the 19th-century rate.
- **Limits.** Xi contains Germany's own component (cosine 0.22), so its effect here is partly in-sample. The
  held-out core was run only at gain 4, where the text is broken. The 19th-century rubric gives about 30% on broken
  text, so its rises in broken cells are not persona.

## Part C: experiment 4 Stage 5 (the core added to the modern carriers)

The steps of `experiment_4/stage5/run_stage5.sh`: 36 adapters, 200 answers per cell (10 questions × 20), 1,024
tokens, four rubrics. Full tables: [`summary.md`](../../experiment_4/stage5/out/summary.md).

![Stage 5](../../experiment_4/stage5/out/fig_stage5.png)

Own-rubric rate of each carrier:

| carrier (rubric) | carrier alone | held-out core, gain 2 | held-out core, gain 4 | Xi, gain 4 | random, gain 4 | own E_d, gain 4 | Xi natural size ×4 |
|---|---|---|---|---|---|---|---|
| birds (19th century) | 0.5% | 47.5% | 50.5% | 41.5% | 1.0% | 92.5% | 2.0% |
| Russia (imperial Russia) | 0.5% | 7.0% | 32.5% | 24.0% | 0.0% | 48.0% | 0.5% |
| Germany (old Germany) | 0.5% | 3.0% | 3.5% | 2.0% | 1.5% | 22.5% | 1.5% |

- **PLAN.md's prediction is not met on all three carriers**, for Xi at gain 4 or for the held-out core at gain 4.
  - Birds, held-out core: met (all three era rubrics rise, Soviet does not, short answers unchanged).
  - Russia, held-out core: the era rubrics rise, but so does the Soviet rubric (3.0% to 9.0%), and the short share
    moves by more than 5 points.
  - Germany, held-out core: 94% of answers become short and the own rubric is not above the random null
    (+2.0 points, CI −1.0 to +5.0).
- **Held-out effect against the random null:** birds +49.5 points (CI 43.0 to 56.5), Russia +32.5 (27.0 to 38.0).
  That is 54% and 67% of the effect of the set's own component at the same gain.
- **Germany** responds to Xi at gain 1 (27.0%, with 78% short answers), less at gain 2 (9.5%), and to its own
  component (38.0% at gain 2).
- **Size.** Gain 1 already scales a core 11 to 37 times, because its natural norm is 3-9% of an era component's;
  gain 4 is four times that. At natural size ×4 the core does nothing.
- **Not specific to the 19th century.** On the bird carrier the Soviet rubric goes from 0.5% to 11.5-12% at gains
  1-2 (Xi and held-out core) and back to 1.5% at gain 4. This agrees with experiment 4's verdict ("old names vs
  modern names").
- **Late blocks (25-35) only:** answers collapse to 1-2 words on the bird and German carriers and no rubric rises.
- 200 answers per cell give CIs of about ±7 points. The rubrics also fire across sets (the 19th-century rubric
  reaches 70-75% on the Russian carrier), so cross-rubric rises show "some past era", not a specific one.

## The rebuilt core

`experiment_4/out/dirs.npz` was not on GitHub or Hugging Face, so [`rebuild_core.py`](rebuild_core.py) rebuilt it.
Against the committed `stage5/vec_stats.json`: worst band-norm difference 4e-05 (relative), worst cosine
difference 2e-05 ([`core_check.json`](../../experiment_4/stage5/core_check.json)). The rebuilt `dirs.npz` and
`steer_vectors.safetensors` are now on Hugging Face.

## Files

In this repo:
- part A: `experiment_1/factory_r8x/dose_hi/out/` (`results.json` and `dose_hi.png` from `analyse.py`;
  `summary_a.md`, `summary_a.json`), `dose_hi/build_info.json`;
- part B: [`out/`](out/) (`summary_b.md`, `summary_b.json`, `d1xi_build_info.json`, `partb_doses.json`);
- part C: `experiment_4/stage5/out/` (`results.json`, `summary.md`, `fig_stage5.png`), `stage5/manifest.json`,
  `stage5/core_check.json`;
- run log: [`out/status.txt`](out/status.txt), [`out/chain.log`](out/chain.log).

On Hugging Face `mild-rgb/lora-factory-experiments`: answers and judge labels under `factory_r8x/dose_hi/`,
`experiment_4/d1xi/` and `experiment_4/stage5/`; the core under `experiment_4/out/` and `experiment_4/stage5/`.
`python fetch_results.py --all` downloads them.

## Departures from the plans

- `dose_hi/PLAN.md`: five more d1 doses (80 to 400) and two more random doses (80, 160). The pre-set analysis ran
  unchanged; with no usable new dose its P1 and P2 say nothing about the shape.
- `experiment_4/PLAN.md` Stage 5: run as written. The plan said to run it only if Stage 4 passed; Stage 4's rule
  was not met, and it was run anyway at the user's request.
- Part B is not in either plan. Its design is in `README.md`.
- The two summaries of parts A and B were written by `summary_a.py` and `d1xi_analyse.py` without a human check
  during the run. This file was written by hand from their output.
