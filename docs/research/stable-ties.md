# Day 5 · Does a steadier sampled layout win more rows?

**Keep the incumbent.** The tie-break changed 2 of 32 decisions. Both
changes lost half a row averaged across four lineups. The other 30 decisions
were identical. The observed mean fell from 6.297 to 6.266 wins out of nine.
The paired change was −0.031 rows per deal, with a descriptive 95% Student t
interval of −0.076 to +0.013. The evidence is inconclusive. With just two
nonzero differences, the interval is especially sensitive to the sample.

## One experimental change

The [previous stability study](adaptive-dealer-2026-w50.md) found that
different samples could reverse the ranking of two layouts. The existing
optimizer can already double its internal sample up to a cap when the
paired lead is uncertain. The experimental shortlist can also fall back to
full search. Neither mechanism resolves ties in a fixed full-search sample.
The opponent profiler updates from observations and was left out of this
static comparison.

The hypothesis was that a steadier layout at equal expected wins would
transfer better to realized opponents. Call
`agents.research_candidate.decide(layouts, mixture, rng, sampled, stable_ties=True)`
to opt in. The default experimental entry point still uses the guarded
shortlist. This option is only exercised by the development pilot. It is
not wired into any registered evaluation or live decision path.

1. Compare the full legal set using the existing optimizer's utilities.
   Only exact ties at the maximum floating-point score qualify. Rounding
   can separate otherwise identical mathematical means.
2. Among those leaders choose the smallest sum of squared **table** wins.
   For equal counts and means this minimizes sample variance. Remaining
   ties retain the first layout. No extra tables are drawn.
3. Put that leader first for the stable optimizer, retaining all legal
   candidates. This adds a utility pass. Both arms undergo independent
   decision validation and reward checks. A change in sampled win total,
   illegal layout or scoring failure aborts the pilot.

## Matched development evidence

We reused the [Day 4 development design](distribution-shift.md). Both
arms saw the same 32 dealer hands, four hypothetical tables per hand,
rules and mixture. Decisions were fixed before scoring against identical
realized layouts. The primary contrast averages the four lineup differences
within each deal before computing the paired interval. The 128 scores per
policy are dependent within deals. Secondary results are descriptive.

| Lineup | Full mean | Stable mean | Full ≥5 | Stable ≥5 | Full p10 | Stable p10 |
|---|---:|---:|---:|---:|---:|---:|
| Reference | 6.844 | 6.813 | 93.75% | 93.75% | 6 | 5.1 |
| Row focused | 5.844 | 5.781 | 84.38% | 81.25% | 4 | 3.1 |
| All Monte Carlo | 5.594 | 5.594 | 75% | 75% | 3 | 3 |
| Mixed | 6.906 | 6.875 | 90.63% | 90.63% | 5.1 | 5.1 |

On deal 10 the sampled scores changed from [2, 4, 6, 7] to [3, 5, 5, 6].
The realized loss was two rows against row-focused opponents. On deal 22
the change from [7, 8, 5, 7] to [6, 8, 7, 6] cost one row each against
reference and mixed opponents. The all-MC weakness from Day 4 persisted.

The mean sampled utility stayed at 6.531. The average within-hand sample
standard deviation fell from 1.170 to 1.130 rows. That measures outcome
variability. Dividing by √4 gives mean estimated standard errors of 0.585
and 0.565. The standard errors of the paired sample differences were 0.577
and 0.707 for the two changed decisions. These are selection-sample
diagnostics. They cannot establish improved accuracy after selecting on
the same four observations.

No illegal layout reached a score. Neither arm uses a fallback. The 95th
percentile selection time rose from 8.93 to 15.65 ms, excluding common
layout and scenario generation. First mover alternated by deal. The
44.26-second run gives a machine-specific cost estimate.

## Replay

From the clean pilot revision with the project dependencies on Linux, use
a fresh output path. The pilot fixes seed 82001, 32 deals, four scenarios
per decision, four per realized MC opponent and a 180-second cooperative
deadline. An outer timeout supplies the hard limit.

```sh
timeout 180 python -m evaluation.uncertainty --output day5.json
```

Both methods ran at `dc6c10c4ac9570663dabc6b617d24e2f8240c00d` with
Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and PyYAML 6.0.3. The policy
selector distinguishes the arms in the same checkout. Later test or
documentation commits change the experiment ID. All 128 incumbent row
vectors and the scenario digest matched Day 4.

- Experiment ID `ae43b5b0319338fe617c1c430941077377ae86e26b32f9a50f5e82f083ead166`
- Scenario SHA-256 `adfc8118ce320068642ada82e3d7429f4b00e9fa7c19cc9c8b44c90a17ad211b`

This is development evidence from a reused seed. No held-out deals were
opened. The result does not justify a promotion trial for this tie-break.

See the [Day 6 paired replication](paired-replication.md) for a fresh development sample and independent policy snapshots.
