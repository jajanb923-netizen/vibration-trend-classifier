# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/jajanb923-netizen/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/jajanb923-netizen/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Python 3.13 standard-library-only entry for the make.fun bounty
[`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

## Run

`main.py` reads one JSON line per `.in` file in `MAKEFUN_INPUT_DIR`
(default `/input`) and writes one JSON line per `.out` file with the
same stem in `MAKEFUN_OUTPUT_DIR` (default `/output`):

```json
{"label": "sustained_rise", "onset_time": 42.09}
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data`. `onset_time` is `null` unless the
label is a change.

## Method

All work is in log-value space (vibration amplitudes are
multiplicative), which makes level shifts, noise and cycles
comparable across baselines from ~0.3 to ~10^5.

1. **Inactive floor mask.** A one-dimensional Otsu split on log
   values finds a low cluster; it is treated as inactive floor
   readings only when it is tight, clearly separated, and tiny in
   absolute terms (median ≤ 0.15). The absolute test matters: on an
   accelerating rise the early baseline sits far below the late
   values and must not be eaten as floor.
2. **Despiking.** Readings deviating strongly from their local
   median are glitches only if the following readings return to the
   baseline; a flagged reading whose followers stay elevated is the
   start of a genuine departure. Glitches still count as active
   readings for the insufficient-data rules.
3. **Rules A / B.** Fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data` regardless of shape.
4. **Changepoint scan.** Time-binned medians (robust to daily /
   weekly cycles, duty-cycle changes and heavy-tail noise) are
   scanned with step and linear-rise models (prefix-sum SSE). A
   step is preferred unless the rise fit is clearly better.
   A change needs reading-level confirmation (≥6 pre-onset readings
   spanning ≥10 days, ≥7 post-onset readings spanning ≥14 days)
   and a material, significant level shift.
5. **Spike scan.** A separate two-changepoint scan finds a bump
   that recovers. A spike needs a large bump (≥ max(0.4, 4σ)),
   ≥8 elevated readings, a held (not rapidly decaying) elevation,
   recovery to within 0.45 log of baseline, and must not start just
   after a long inactive stretch (that is a restart transient).
   An accelerating rise the single-changepoint scan misses is
   rescued by a pinned-quadratic broken-line search.
6. **Rule C.** If no confirmed change exists and only a 2–5 reading
   elevated tail sits at the very end (last active minus the
   midpoint between the last pre-departure and first tail reading
   under 7 days), the case is `insufficient_data`. The tail must
   clear the baseline by 0.4 log against a high quantile of recent
   readings, so recurring operating levels do not trigger it.
7. **Shape.** A significant sustained post slope whose rise
   explains most of the level shift is `sustained_rise`; a
   recovered elevation is `spike_recovery`; otherwise a persistent
   level shift is `step_stable`.
8. **Onset.** Steps/spikes: midpoint of the raw adjacent readings
   bracketing the first sustained departure (threshold at half the
   level shift, so correlated-noise excursions cannot trigger
   early). Rises: pinned broken-line search on the readings — the
   breakpoint where a quadratic pinned to the pre level best fits
   the departure, averaged with the centre of the near-optimal
   plateau.

## Local results

- Public dev examples: **8/8** (labels + onsets within the
  checker's ±4-day bracket tolerance; verified with the kit's own
  checker on dev-1, dev-4, dev-7).
- Self-generated synthetic suites (25 edge cases each: linear /
  accelerating / two-stage / slowing rises, abrupt / gap / ramp /
  small / overshoot steps, full / partial spikes, restart
  transients, inactive periods, two operating levels, glitches,
  rules A / B / C, weekly cycles, heavy-tail noise): **24/25,
  23/25, 20/25** across three random seeds. The remaining misses
  are slow-rise onsets landing 1–9 days outside the ±4-day
  tolerance on the slowest synthetic rises (0.02–0.03 log/day),
  where the onset is only weakly identified from the data.
- A simpler tertile-comparison variant scored 5/8 on dev and
  11/9/11 on the synthetic suites, so the changepoint design was
  kept.
- Deterministic: two runs on the dev set produce byte-identical
  outputs. Worst-case runtime 0.43 s on a 30,000-reading series
  (cap is 1.2 s per case). No network, no imports beyond the
  standard library.
