"""Independent checks of the fixed development comparison."""

import sys

import numpy as np
import pytest

from agents.opponent_simulator import arrange
from evaluation import replication as study
from game.deck import deal
from game.hand_ranking import Rules


def test_paired_uncertainty_counts_deals_once():
    # Deal means differ by +1 and -0.5. Eight lineup scores are only two pairs.
    base = {name: [1, 1, 1] for name in study.LINEUPS}
    better = {name: [2, 1, 1] for name in study.LINEUPS}
    worse = dict(base, mixed=[0, 0, 1])
    records = [dict(changed=True, champion=base, challenger=other) for other in (better, worse)]
    runs = {arm: {'decisions': [{'seconds': .01}, {'seconds': .02}], 'peak_rss_bytes': 42}
            for arm in study.METHODS}
    result = study.summarize(records, runs)
    paired = result['paired_rows']
    assert paired['n'] == 2 and paired['mean'] == .25
    assert paired['low'] == pytest.approx(.25 - .75 * 12.706204736)
    assert result['by_population']['mixed']['mean'] == -.5
    assert result['improved'] == result['worse'] == 1
    assert result['policies']['challenger']['row_means'] == [1.375, .875, 1]
    runs['challenger']['decisions'][0]['seconds'] = float('nan')
    with pytest.raises(ValueError, match='duration'):
        study.summarize(records, runs)


def test_both_snapshots_get_only_matched_observations(monkeypatch):
    rules = Rules()
    rng = np.random.default_rng(93)
    hands = deal(rng)
    layouts = [arrange(hand, 'balanced', rules, rng) for hand in hands]
    tables = [(hands, {name: layouts[1:] for name in study.research.POPULATIONS})] * 2
    observations = [(hands[0], [[[1, 2, 3]] * 3] * 4, 101)] * 2
    pins = {'champion_sha': study.CHAMPION, 'challenger_sha': study.CHALLENGER, 'referee_sha': 'c' * 40}
    snapshots = {}
    monkeypatch.setattr(study.research, 'pinned_revisions', lambda *a, **kw: pins)
    monkeypatch.setattr(study.research, 'export_revision', lambda root, sha, path: snapshots.update({path: sha}))
    monkeypatch.setattr(study.research, 'cases', lambda *a: (observations, tables))
    monkeypatch.setattr(study, 'load_rules', lambda path: rules)

    def evaluate(path, payload, remaining):
        assert 0 < remaining() <= 45
        method = {study.CHAMPION: 'full', study.CHALLENGER: 'stable_ties'}[snapshots[path]]
        assert payload == {'method': method, 'rules': rules.metadata(), 'observations': observations,
                           'mixture': study.research.DEFAULT_MIXTURE}
        return {'decisions': [{'seconds': .1, 'layout': layouts[0]}] * 2, 'peak_rss_bytes': 1}

    monkeypatch.setattr(study.research, '_evaluate', evaluate)
    report = study.benchmark(smoke=True)
    assert len(snapshots) == 2 and report['design']['purpose'] == 'smoke'
    assert report['summary']['changed'] == 0
    assert report['summary']['paired_rows']['mean'] == 0
    assert report['design']['opponent_policies']['mixed'] == ['random', 'middle', 'mc']
    ticks = iter([0, 45])
    monkeypatch.setattr(study, 'monotonic', lambda: next(ticks))
    with pytest.raises(TimeoutError):
        study.benchmark(smoke=True)


def test_incomplete_mismatched_or_fouled_pairs_stop_before_inference():
    rng = np.random.default_rng(13)
    hands = deal(rng)
    observations = [(hands[0], [[[1, 2, 3]] * 3] * 4, 1)]
    runs = {arm: {'decisions': [{'layout': []}]} for arm in study.METHODS}
    with pytest.raises(ValueError, match='hand mismatch'):
        study.score_pairs(observations, [(deal(rng), {})], runs, Rules(), 1)
    with pytest.raises(ValueError, match='fouled'):
        study.score_pairs(observations, [(hands, {})], runs, Rules(), 1)
    runs['challenger']['decisions'].clear()
    with pytest.raises(ValueError, match='shorter'):
        study.score_pairs(observations, [(hands, {})], runs, Rules(), 1)


def test_replication_cannot_enter_heldout_or_replace_evidence(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='independently registered'):
        study.research.validate_experiment(64, 4, 82006, 'heldout', 'full', 240)
    with pytest.raises(ValueError, match='Unknown'):
        study.research.validate_experiment(64, 4, 123, 'heldout', 'stable_ties', 240)
    path = tmp_path / 'existing'
    path.write_text('original')
    monkeypatch.setattr(sys, 'argv', ['replication', '--output', str(path)])
    with pytest.raises(SystemExit):
        study.main()
    assert path.read_text() == 'original'


def test_different_sample_totals_abort_even_before_realized_scoring(monkeypatch):
    observations = [((1,), [[[1, 2, 3]] * 3] * 4, 1)]
    runs = {arm: {'decisions': [{'layout': n}]} for n, arm in enumerate(study.METHODS)}
    monkeypatch.setattr(study, 'sampled_wins', lambda hand, rules, layout, sample: np.array([layout]))
    with pytest.raises(ValueError, match='sampled objective'):
        study.score_pairs(observations, [([(1,)], {})], runs, Rules(), 1)
