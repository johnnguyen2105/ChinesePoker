"""Paired development pilot for the full-search stability tie-break."""

import argparse
import json
from pathlib import Path
from time import monotonic, perf_counter

import numpy as np

from agents.decision_guard import verified_decision
from agents.monte_carlo_optimizer import optimize
from agents.opponent_simulator import DEFAULT_MIXTURE
from agents.research_candidate import decide
from evaluation import research, robustness
from evaluation.metrics import interval
from game.hand_ranking import load_rules
from game.layout import enumerate_layouts

DEALS, BUDGET, MAX_SECONDS = 32, 4, 180


def choose(layouts, sample, seed, stable):
    rng = np.random.default_rng(seed)
    started = perf_counter()
    if stable:
        decision = decide(layouts, DEFAULT_MIXTURE, rng, sample, stable_ties=True)
    else:
        decision = optimize(layouts, DEFAULT_MIXTURE, rng, sampled=sample)
        decision = verified_decision(layouts.hand, layouts.rules, decision, len(sample),
                                     legal_count=len(layouts.ids))
    return decision, {
        'seconds': perf_counter() - started,
        'partition': decision.partition_id,
        'scenarios': decision.scenarios,
        'sample_mean': decision.expected_wins,
        'table_sd': float(np.std(decision.table_wins, ddof=1)),
        'mean_se': decision.standard_error,
        'table_wins': decision.table_wins,
    }


def compare(observation, table, rules, index):
    hand, ranks, seed = observation
    layouts = enumerate_layouts(hand, rules)
    sample = np.asarray(ranks, dtype=np.int64)
    sample.setflags(write=False)
    # Alternate first mover to distribute warm-cache effects.
    order = ('full', 'stable') if index % 2 == 0 else ('stable', 'full')
    choices = {name: choose(layouts, sample, seed, name == 'stable') for name in order}
    full, stable = choices['full'][0], choices['stable'][0]
    if sum(full.table_wins) != sum(stable.table_wins):
        raise ValueError('Tie-break changed the sampled objective')
    gap = np.subtract(stable.table_wins, full.table_wins)
    record = {'deal': index + 1, 'paired_sample_se': float(gap.std(ddof=1) / np.sqrt(len(gap)))}
    # No realized table data enters either decision.
    for name, (decision, details) in choices.items():
        record[name] = {**details, **robustness.score_deal(*table, decision.layout, rules)}
    return record


def summarize(records):
    arms = {name: [record[name] for record in records] for name in ('full', 'stable')}
    metrics = {}
    for name, rows in arms.items():
        metrics[name] = {
            **robustness.summarize(rows),
            'p95_choice_seconds': float(np.quantile([row['seconds'] for row in rows], .95)),
            'mean_sample_sd': float(np.mean([row['table_sd'] for row in rows])),
        }
    deltas = {}
    for population in metrics['full']['by_population']:
        deltas[population] = [sum(row['stable']['rows'][population]) - sum(row['full']['rows'][population])
                              for row in records]
    per_deal = np.mean(list(deltas.values()), axis=0)
    return {
        'policies': metrics,
        'changed': sum(row['stable']['partition'] != row['full']['partition'] for row in records),
        'deals_improved': int((per_deal > 0).sum()), 'deals_worse': int((per_deal < 0).sum()),
        'paired_rows': interval(per_deal),
        'paired_by_population': {name: interval(values) for name, values in deltas.items()},
    }


def pilot():
    started = monotonic()

    def remaining():
        if monotonic() - started >= MAX_SECONDS:
            raise TimeoutError('Development pilot exceeded time limit')

    root = research.ROOT
    sha = research._git(root, 'rev-parse', 'HEAD').decode().strip()
    pins = research.pinned_revisions(root, sha, sha, extra_referee_files=(
        'evaluation/uncertainty.py', 'evaluation/robustness.py', 'config/rules.yaml'))
    rules = load_rules(root / 'config/rules.yaml')
    design = research.experiment_design(rules, DEALS, BUDGET, robustness.SEED)
    policies = design['opponent_policies']
    policies['mixed'] = [policies[key][seat] for seat, key in enumerate(robustness.MIXED_SOURCES)]
    design['populations'].append('mixed')
    design.update(pins, purpose='development', methods=['full', 'stable_ties'], max_seconds=MAX_SECONDS,
                  environment=research.experiment_environment(), rules_sha256=robustness.digest(design['rules']))
    observations, tables = research.cases(rules, DEALS, BUDGET, robustness.SEED, remaining)
    records = []
    for i, (observation, table) in enumerate(zip(observations, tables, strict=True)):
        remaining()
        records.append(compare(observation, table, rules, i))
    if len(records) != DEALS:
        raise ValueError('Incomplete development pilot')
    summary = summarize(records)
    remaining()
    return {'design': design, 'experiment_id': robustness.digest(design),
            'scenario_sha256': robustness.digest([observations, tables]),
            'command': ['python', '-m', 'evaluation.uncertainty', '--output', '<fresh-output>'],
            'records': records, 'summary': summary, 'elapsed_seconds': monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    path = parser.parse_args().output
    if path.exists() or path.is_symlink() or not path.parent.is_dir():
        parser.error('Use a fresh output path in an existing directory')
    result = json.dumps(pilot(), allow_nan=False, indent=2)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(result + '\n')


if __name__ == '__main__':
    main()
