"""Development-only distribution shift on matched four-player tables."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from evaluation import research
from evaluation.metrics import interval
from game.hand_ranking import load_rules
from game.scoring import score_table

SEED = 82001
# Reuse each seat's original hand and layout even in the mixed condition.
MIXED_SOURCES = ('reference', 'row_focused', 'monte_carlo')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def score_deal(hands, opponents, layout, rules):
    mixed = [opponents[name][seat] for seat, name in enumerate(MIXED_SOURCES)]
    populations = {**opponents, 'mixed': mixed}
    rows = {name: score_table(hands, [layout, *others], rules)['per_row_wins']
            for name, others in populations.items()}
    return {'duplicate_faces': 13 - len({card % 52 for card in hands[0]}), 'rows': rows}


def summarize(records):
    # Rows and populations within a deal are dependent. Pair before computing uncertainty.
    matrix = {name: np.array([record['rows'][name] for record in records])
              for name in (*research.POPULATIONS, 'mixed')}
    wins = {name: rows.sum(axis=1) for name, rows in matrix.items()}
    reference = wins['reference']
    heavy = np.array([record['duplicate_faces'] >= 2 for record in records])
    metrics = {}
    for name, totals in wins.items():
        metrics[name] = {
            'mean_rows': float(totals.mean()),
            'majority_rate': float((totals >= 5).mean()),
            'p10_rows': float(np.quantile(totals, .1)),
            'minimum_rows': int(totals.min()),
            'mean_by_row': matrix[name].mean(axis=0).tolist(),
            'duplicate_heavy_mean': float(totals[heavy].mean()) if heavy.any() else None,
            'delta_vs_reference': interval(totals - reference),
        }
    # A fixed policy has no history. Reuse its scores and compare the same post-switch deals.
    mid = len(records) // 2
    after = wins['monte_carlo'][mid:]
    return {
        'by_population': metrics,
        'worst_mean_rows': min(row['mean_rows'] for row in metrics.values()),
        'duplicate_heavy_deals': int(heavy.sum()),
        'switch': {'after_deals': mid, 'before_mean': float(reference[:mid].mean()),
                   'after_mean': float(after.mean()),
                   'post_switch_delta_vs_reference': interval(after - reference[mid:])},
    }


def benchmark(champion, *, deals=32, budget=4, max_seconds=180):
    if any(type(x) is not int for x in (deals, budget, max_seconds)) or deals < 4 or deals % 2:
        raise ValueError('Use integer limits and an even number of at least four deals')
    research.validate_experiment(deals, budget, SEED, 'smoke', 'full', max_seconds)
    started = time.monotonic()

    def remaining():
        seconds = max_seconds - (time.monotonic() - started)
        if seconds <= 0:
            raise TimeoutError('Robustness evaluation timed out')
        return seconds

    pins = research.pinned_revisions(research.ROOT, champion, champion,
                                     extra_referee_files=('evaluation/robustness.py',))
    with tempfile.TemporaryDirectory() as directory:
        snapshot = Path(directory).resolve()
        research.export_revision(research.ROOT, champion, snapshot)
        rules = load_rules(snapshot / 'config/rules.yaml')
        design = research.experiment_design(rules, deals, budget, SEED)
        policies = design['opponent_policies']
        policies['mixed'] = [policies[name][seat] for seat, name in enumerate(MIXED_SOURCES)]
        design['populations'].append('mixed')
        design.update(version=1, purpose='development', champion_sha=champion, method='full',
                      referee_sha=pins['referee_sha'], max_seconds=max_seconds,
                      rules_sha256=digest(design['rules']), environment=research.experiment_environment())
        observations, tables = research.cases(rules, deals, budget, SEED, remaining)
        payload = {'rules': design['rules'], 'method': 'full',
                   'mixture': design['hypothetical_mixture'], 'observations': observations}
        run = research._evaluate(snapshot, payload, remaining)

    decisions = run['decisions']
    records = [score_deal(hands, opponents, decision['layout'], rules)
               for (hands, opponents), decision in zip(tables, decisions, strict=True)]
    if len(records) != deals:
        raise ValueError('Incomplete robustness matrix')
    seconds = np.array([decision['seconds'] for decision in decisions])
    if not np.isfinite(seconds).all() or (seconds < 0).any():
        raise ValueError('Invalid decision timing')
    report = {
        'design': design, 'experiment_id': digest(design), 'scenario_sha256': digest([observations, tables]),
        'records': records, **summarize(records),
        'p95_decision_seconds': float(np.quantile(seconds, .95)), 'peak_rss_bytes': run['peak_rss_bytes'],
        'tables_verified': deals * len(policies), 'illegal_arrangements': 0,  # Scoring aborts on any foul.
        'command': ['python', '-m', 'evaluation.robustness', '--champion', champion, '--deals', str(deals),
                    '--budget', str(budget), '--max-seconds', str(max_seconds), '--output', '<fresh-output>'],
    }
    report['elapsed_seconds'] = max_seconds - remaining()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument('--champion', required=True, help='Trusted local policy commit (full SHA)')
    parser.add_argument('--deals', type=int)
    parser.add_argument('--budget', type=int)
    parser.add_argument('--max-seconds', type=int)
    parser.add_argument('--output', type=Path, required=True)
    options = vars(parser.parse_args())
    path = options.pop('output')
    if path.exists() or path.is_symlink() or not path.parent.is_dir():
        parser.error('Use a fresh output path in an existing directory')
    result = json.dumps(benchmark(**options), allow_nan=False, indent=2)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(result + '\n')


if __name__ == '__main__':
    main()
