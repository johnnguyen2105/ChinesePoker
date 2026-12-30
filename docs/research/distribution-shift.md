# Day 4 · Dealer performance under distribution shift

**Development finding.** The incumbent won 1.25 fewer rows out of nine per
deal against three Monte Carlo opponents than against the reference lineup.
The paired 95% Student t interval was −1.67 to −0.83 rows. The front row
accounted for 1.00 of the 1.25 lost wins. This is a reason to investigate
sensitivity to opponent assumptions. No challenger was evaluated or promoted.

## Design

The primary question was whether the fixed full-search dealer loses rows
when the reference lineup is replaced by three Monte Carlo (MC) opponents.
The four-player referee generated 32 independent physical deals from two
decks. Within each deal, all four lineups used the same four hands and the
same dealer layout. The dealer saw only its own hand, the rules, private
randomness and four hypothetical tables. Its assumed distribution gave
equal weight to random, greedy, balanced, front and middle strategies.
MC was absent from that distribution. Each realized MC seat sampled four
tables from its own hand using the existing random/balanced opponent model.

| Development lineup | Opponents in seat order | Mean wins | ≥5 wins | 10th percentile | Minimum | Front / middle / back means |
|---|---|---:|---:|---:|---:|---|
| Reference | random, greedy, balanced | 6.844 | 93.75% | 6 | 3 | 2.47 / 2.22 / 2.16 |
| Row focused | front, middle, balanced | 5.844 | 84.38% | 4 | 2 | 1.78 / 1.66 / 2.41 |
| Mixed | random, middle, MC | 6.906 | 90.63% | 5.1 | 3 | 2.25 / 2.16 / 2.50 |
| All MC | MC, MC, MC | 5.594 | 75.00% | 3 | 0 | 1.47 / 1.91 / 2.22 |

Each mixed seat reuses the layout already scored for that seat under the
corresponding policy. The table reports empirical rates and linearly
interpolated percentiles. The sampling unit is the deal. The 128 scored
tables yield 32 paired differences for each comparison. Only the all-MC
contrast was primary. Other comparisons and subgroups are descriptive,
without a multiple-comparison adjustment.

- **Switch after deal 16.** The first half averaged 7.00 reference wins.
  The second half averaged 5.75 all-MC wins. On those same last 16 deals
  the reference averaged 6.6875, giving a matched change of −0.9375.
  The dealer had no memory. This measures exposure to a changed lineup.
  Online adaptation remains unmeasured.
- **Duplicate faces.** Thirteen dealer hands contained at least two pairs
  of physical copies of the same face. Reference and all-MC means on this
  subset were 7.00 and 5.92. Rare legal states outside this draw remain
  untested.
- **Safety and cost.** All 128 tables passed the independent scorer with
  zero illegal layouts. A foul or verification error aborts the run.
  Full search has no shortlist fallback. The 95th percentile decision time
  was 58.8 ms with samples already supplied. Peak worker memory was 169.7 MiB.
  Total elapsed time was 44.43 s. Timing depends on the machine.

## Held-out boundary

Reserve two distinct lineups for independent future evaluation. The
concentrated lineup uses front, front, MC. The heterogeneous lineup uses
MC, balanced, middle. A future holdout must use fresh, privately registered
deals and a separately frozen protocol. Neither lineup is scored here.
This development command accepts no seed or holdout input. It cannot provide
promotion evidence. The pilot size was chosen for a bounded diagnostic run,
and the small tail samples do not establish performance on unseen strategies.

## Reproduce the pilot

Use a clean, trusted Linux checkout with the repository dependencies.
The pilot used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and PyYAML 6.0.3.
Use a trusted local champion commit. Its policy runs in a subprocess with
the same local filesystem access. Run from the repository root.

```sh
python -m evaluation.robustness --champion f1d1ca17ad3bd7c41b846bfaf2399232273c1662 --deals 32 --budget 4 --max-seconds 180 --output day4.json
```

Seed 82001 is reserved for development. The configured rules allow duplicate
faces and equal rows, forbid five of a kind and award ties to the dealer.
The command accepts 4–64 even deals, 2–24 hypothetical tables per decision
and a 1–900 second runtime budget. Case generation checks the deadline
between deals. Use an outer timeout for a hard wall-clock limit.

The JSON includes deal-level row counts, design, rules digest, timings and
replay arguments. A fresh output path is required. The pilot referee was
`0cc7a9c96cc8b07ea9b0797668051e4fd420e7dc`. The experiment ID includes
the referee revision and environment. Compare the scenario digest and
deal-level scores when replaying on a later documentation or test commit.

- Experiment ID `4206d11e70c1db54ecb54db0378eba0b45145039ae165e570d7e9c46d0a05198`
- Scenario SHA-256 `adfc8118ce320068642ada82e3d7429f4b00e9fa7c19cc9c8b44c90a17ad211b`
