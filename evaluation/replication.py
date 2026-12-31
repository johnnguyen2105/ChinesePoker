"""Fixed development replication of the stable tie-break, never a promotion trial."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from agents.reward import sampled_wins
from evaluation import research, robustness
from evaluation.metrics import interval
from game.hand_ranking import load_rules

CHAMPION = '076581f33d94bb7d880089895f8d8863b876fec5'
CHALLENGER = 'dc6c10c4ac9570663dabc6b617d24e2f8240c00d'
METHODS = {'champion': 'full', 'challenger': 'stable_ties'}
LINEUPS = (*research.POPULATIONS, 'mixed')


def score_pairs(observations, tables, runs, rules, deals):
    records = []
    for observation, (hands, opponents), full, stable in zip(
            observations, tables, runs['champion']['decisions'], runs['challenger']['decisions'], strict=True):
        hand, ranks, _ = observation
        if tuple(hand) != tuple(hands[0]):
            raise ValueError('Dealer hand mismatch')
        sample = np.asarray(ranks, dtype=np.int64)
        if sampled_wins(hand, rules, full['layout'], sample).sum() != sampled_wins(
                hand, rules, stable['layout'], sample).sum():
            raise ValueError('Tie-break changed the sampled objective')
        record = {'changed': full['layout'] != stable['layout']}
        for arm, decision in (('champion', full), ('challenger', stable)):
            record[arm] = robustness.score_deal(hands, opponents, decision['layout'], rules)['rows']
        records.append(record)
    if len(records) != deals:
        raise ValueError('Incomplete paired sample')
    return records


def summarize(records, runs):
    metrics, wins = {}, {}
    for arm in METHODS:
        rows = np.asarray([[r[arm][name] for name in LINEUPS] for r in records])
        totals = wins[arm] = rows.sum(axis=2)
        seconds = np.asarray([d['seconds'] for d in runs[arm]['decisions']])
        if not np.isfinite(seconds).all() or (seconds <= 0).any():
            raise ValueError('Invalid decision duration')
        metrics[arm] = {
            'mean_rows': float(totals.mean()), 'majority_rate': float((totals >= 5).mean()),
            'row_means': rows.mean(axis=(0, 1)).tolist(), 'p10': float(np.quantile(totals, .1)),
            'population_means': dict(zip(LINEUPS, totals.mean(axis=0).tolist(), strict=True)),
            'p95_seconds': float(np.quantile(seconds, .95)), 'peak_rss_bytes': runs[arm]['peak_rss_bytes'],
        }
    delta = wins['challenger'] - wins['champion']
    # Each deal contributes once, including unchanged decisions.
    primary = delta.mean(axis=1)
    return {'policies': metrics, 'paired_rows': interval(primary),
            'by_population': {name: interval(delta[:, i]) for i, name in enumerate(LINEUPS)},
            'changed': sum(record['changed'] for record in records),
            'improved': int((primary > 0).sum()), 'worse': int((primary < 0).sum())}


def benchmark(*, smoke=False):
    deals, seed, limit = (2, 82001, 45) if smoke else (64, 82006, 240)
    budget = 4
    started = monotonic()

    def remaining():
        seconds = limit - (monotonic() - started)
        if seconds <= 0:
            raise TimeoutError('Replication deadline exceeded')
        return seconds

    root = research.ROOT
    pins = research.pinned_revisions(root, CHAMPION, CHALLENGER, extra_referee_files=(
        'evaluation/replication.py', 'evaluation/robustness.py', 'config/rules.yaml'))
    rules = load_rules(root / 'config/rules.yaml')
    design = research.experiment_design(rules, deals, budget, seed)
    policies = design['opponent_policies']
    policies['mixed'] = [policies[name][i] for i, name in enumerate(robustness.MIXED_SOURCES)]
    design.update(pins, purpose='smoke' if smoke else 'development', methods=METHODS,
                  populations=list(LINEUPS), max_seconds=limit, environment=research.experiment_environment(),
                  primary='mean rows, challenger minus champion, equal lineup weights within deal')
    observations, tables = research.cases(rules, deals, budget, seed, remaining)
    runs = {}
    for arm, method in METHODS.items():
        with TemporaryDirectory() as directory:
            snapshot = Path(directory).resolve()
            research.export_revision(root, pins[arm + '_sha'], snapshot)
            if load_rules(snapshot / 'config/rules.yaml') != rules:
                raise ValueError('Policy and referee rules differ')
            payload = {'method': method, 'rules': design['rules'], 'mixture': design['hypothetical_mixture'],
                       'observations': observations}
            runs[arm] = research._evaluate(snapshot, payload, remaining)
    records = score_pairs(observations, tables, runs, rules, deals)
    return {'design': design, 'experiment_id': robustness.digest(design),
            'scenario_sha256': robustness.digest([observations, tables]), 'records': records,
            'summary': summarize(records, runs), 'elapsed_seconds': limit - remaining()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error('Use a fresh output path in an existing directory')
    report = json.dumps(benchmark(smoke=args.smoke), allow_nan=False, indent=2)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(report + '\n')


if __name__ == '__main__':
    main()
