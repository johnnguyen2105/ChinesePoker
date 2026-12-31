# Day 6 · Do steadier ties transfer to fresh deals?

**Keep full search active.** On 64 fresh development deals the stable tie-break
changed three layouts. Two changes lost rows and one gained rows. Mean dealer
wins fell by 0.0078 out of nine. The evidence is inconclusive. This study
does not establish improvement, degradation or non-inferiority.

## Frozen comparison

The [Day 5 pilot](stable-ties.md) used a previously inspected sample and saw
only two changes. We tested the same hypothesis once with a new development
seed, 82006. A policy that minimizes sampled table variance among tied
leaders might win more rows against realized opponents.

| Role | Commit | Selection |
|---|---|---|
| Champion | `076581f33d94bb7d880089895f8d8863b876fec5` | Full legal search |
| Challenger | `dc6c10c4ac9570663dabc6b617d24e2f8240c00d` | Full search with `stable_ties=True` |
| Referee | `b7516bb858c7ebe7f38c52418e45459a811cc296` | [Development replication](../../evaluation/replication.py) |

Both snapshots use the same provisional two-deck rules. Duplicate faces
and equal rows are legal, five of a kind is forbidden and the dealer wins
comparison ties. Each of four players receives 13 physical cards.

The policies each saw the same dealer hand, seed and four hypothetical
tables per deal. The hypothetical mixture weights random, greedy, balanced,
front and middle equally. Each realized Monte Carlo opponent used four
draws. The mixed lineup reused the corresponding seats. In all, 256 shared
hypothetical tables and 768 realized-opponent draws supported 512 table
scores across both arms.

## Paired results

For each deal, subtract full from stable row wins in each lineup, then
average those four differences. The primary estimate averages all 64
deal differences, including zeros. The [paired data](day6-paired.csv)
give the eight scores per deal and that final difference.

| Metric | Full | Stable | Stable minus full |
|---|---:|---:|---:|
| Mean rows out of nine | 5.3867 | 5.3789 | −0.0078 |
| At least five wins | 69.53% | 69.14% | −0.39 percentage points |
| Front wins out of three | 1.7148 | 1.6875 | −0.0273 |
| Middle wins | 1.7930 | 1.7930 | 0 |
| Back wins | 1.8789 | 1.8984 | +0.0195 |
| Pooled tenth percentile | 3 | 3 | 0 |
| Decision p95 | 35.58 ms | 39.08 ms | +3.50 ms |
| Worker peak RSS | 170.15 MiB | 170.28 MiB | +0.13 MiB |

Deal 44 lost one comparison against all-MC. Deal 54 lost one each against
row-focused, all-MC and mixed. Deal 59 gained one each against reference
and row-focused. The net loss was two comparisons over 256 matched tables.
The all-MC lineup was again the hardest for both arms.

| Opponents by seat | Full | Stable | Difference | Descriptive 95% interval |
|---|---:|---:|---:|---:|
| Random, greedy, balanced | 6.078 | 6.094 | +0.016 | −0.016 to +0.047 |
| Front, middle, balanced | 4.922 | 4.922 | 0 | −0.045 to +0.045 |
| MC, MC, MC | 4.500 | 4.469 | −0.031 | −0.075 to +0.013 |
| Random, middle, MC | 6.047 | 6.031 | −0.016 | −0.047 to +0.016 |

The primary paired standard deviation was 0.1176. Using Student's t with
63 degrees of freedom gives a descriptive 95% interval of **−0.0372 to
+0.0216** rows. Day 5's SD of about 0.123 suggested roughly 24 deals for
a nominal ±0.05 half-width under a normal approximation. We used the
supported maximum of 64 because changes were rare. With only three nonzero
pairs, coverage is uncertain. The exact binomial 95% interval for the
layout change frequency is 0.98% to 13.09%. Secondary contrasts are
exploratory, with no multiplicity adjustment or subgroup claims.

## Decision and safety

We used the [registration defaults](../../evaluation/research_registration.py)
as development targets. The mean missed +0.10 and the lower bound missed
the requirement to exceed zero. All population lower bounds exceeded
−0.25, the pooled tenth percentile held steady and p95 stayed below
both 2 seconds and 1.25 times full. A single sequential run cannot
establish a speed difference. Timing includes layout enumeration and
validation, unlike Day 5's selection-only timing. The safety and cost
checks alone cannot justify promotion.

- Both workers passed their decision guards. The referee independently
  recounted sampled wins and found equal totals on all 64 pairs. Zero
  fouled arrangements reached a score. Neither arm invoked fallback.
- Each snapshot ran in a fresh interpreter. The tested input contract
  excludes realized opponents. Tests also exercise hidden-card changes,
  invalid layouts and bounded fallback. No unauthorized observation was
  detected in those checks. Processes share a local filesystem, so use
  only trusted revisions.
- No held-out data was accessed. The registered experimental selector
  runs the guarded shortlist. It cannot reproduce this tie-break. No
  independently supervised registration or held-out sample was available.
  A future trial would need those controls and a justified sample size
  before scoring. Preserve the current model and review these limitations
  in Day 7.

## Replay

Use a clean checkout of the referee commit with both policy commits
available locally. The two-deal smoke run used seed 82001 and took 9.34 s.
The separate development run took 117.07 s on Linux with two CPUs and
8 GiB available, Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and PyYAML
6.0.3. Use fresh paths and an outer timeout for the hard limit.

```sh
timeout 45 python -m evaluation.replication --smoke --output smoke.json
timeout 240 python -m evaluation.replication --output replication.json
```

The experiment ID includes the referee and environment. Compare paired
scores and scenario identity separately from machine-dependent timings.

- Experiment ID `649fefd0e49bb4cae6ac997d95775bc6ed144e843773975f8870ff2706cf13cd`
- Scenario SHA-256 `785210efec85458fa98d66615fa80c7d4888adfeceadf10082d061353779ba4d`
