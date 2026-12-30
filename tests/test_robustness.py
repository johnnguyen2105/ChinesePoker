"""Development matrix invariants. No held-out samples or policy snapshots required."""
import sys

import numpy as np
import pytest

from agents.opponent_simulator import arrange
from evaluation import robustness as bench
from evaluation.metrics import interval
from game.deck import deal
from game.hand_ranking import Rules
from game.scoring import score_table


def test_fixed_layout_and_mixed_seats_use_the_same_physical_table():
    rng = np.random.default_rng(102)
    hands = deal(rng)
    rules = Rules()
    dealer = arrange(hands[0], 'balanced', rules, rng)
    opponents = {name: [arrange(hand, 'random', rules, rng) for hand in hands[1:]]
                 for name in bench.research.POPULATIONS}
    result = bench.score_deal(hands, opponents, dealer, rules)
    mixed = [opponents['reference'][0], opponents['row_focused'][1], opponents['monte_carlo'][2]]
    for name, layouts in dict(opponents, mixed=mixed).items():
        assert result['rows'][name] == score_table(hands, [dealer, *layouts], rules)['per_row_wins']
    assert result['duplicate_faces'] == len(set(hands[0]) & {card + 52 for card in hands[0]})
    with pytest.raises(ValueError):
        bench.score_deal(hands, opponents, opponents['reference'][0], rules)


def test_switch_and_tail_pair_by_deal_not_row_or_population():
    records = [{'duplicate_faces': i, 'rows': {
        'reference': [i, 2, 2], 'row_focused': [2, 2, 3],
        'monte_carlo': [1, i, 1], 'mixed': [0, 1, i]}} for i in range(4)]
    report = bench.summarize(records)
    reference = report['by_population']['reference']
    assert reference['majority_rate'] == .75
    assert reference['p10_rows'] == pytest.approx(4.3)
    assert reference['mean_by_row'] == [1.5, 2, 2]
    assert reference['duplicate_heavy_mean'] == 6.5
    assert report['duplicate_heavy_deals'] == 2
    assert report['worst_mean_rows'] == 2.5
    assert report['by_population']['monte_carlo']['delta_vs_reference'] == interval([-2] * 4)
    assert report['switch'] == {'after_deals': 2, 'before_mean': 4.5, 'after_mean': 4.5,
                                'post_switch_delta_vs_reference': interval([-2, -2])}
    assert bench.summarize(records[:2])['by_population']['mixed']['duplicate_heavy_mean'] is None


@pytest.mark.parametrize('options', [{'deals': 2}, {'deals': 5}, {'deals': 66}, {'budget': True},
                                     {'budget': 25}, {'max_seconds': 0}, {'max_seconds': 901}])
def test_out_of_budget_stops_before_revision_lookup(monkeypatch, options):
    monkeypatch.setattr(bench.research, 'pinned_revisions', lambda *a, **kw: pytest.fail('revision lookup'))
    with pytest.raises(ValueError):
        bench.benchmark('a' * 40, **options)


def test_dealer_payload_excludes_real_opponents_and_scores_once_per_condition(monkeypatch):
    rng = np.random.default_rng(52)
    hands = deal(rng)
    rules = Rules()
    layouts = [arrange(hand, 'balanced', rules, rng) for hand in hands]
    observations = [(hands[0], [[[1, 2, 3]] * 3] * 2, 101)] * 4
    tables = [(hands, {name: layouts[1:] for name in bench.research.POPULATIONS})] * 4
    monkeypatch.setattr(bench.research, 'pinned_revisions', lambda *a, **kw: {'referee_sha': 'b' * 40})
    monkeypatch.setattr(bench.research, 'export_revision', lambda *a: None)
    monkeypatch.setattr(bench, 'load_rules', lambda path: rules)
    monkeypatch.setattr(bench.research, 'cases', lambda *a: (observations, tables))

    def evaluate(snapshot, payload, remaining):
        assert payload == {'method': 'full', 'observations': observations, 'rules': rules.metadata(),
                           'mixture': bench.research.DEFAULT_MIXTURE}
        assert 0 < remaining() <= 180
        return {'decisions': [{'layout': layouts[0], 'seconds': .1}] * 4, 'peak_rss_bytes': 100}

    monkeypatch.setattr(bench.research, '_evaluate', evaluate)
    report = bench.benchmark('a' * 40, deals=4, budget=2)
    assert report['design']['purpose'] == 'development'
    assert report['design']['seed'] in bench.research.DEVELOPMENT_SEEDS
    assert report['design']['opponent_policies']['mixed'] == ['random', 'middle', 'mc']
    assert report['tables_verified'] == 16 and report['illegal_arrangements'] == 0
    assert 'mixed' not in bench.research.POPULATIONS
    times = iter([0, 181])
    monkeypatch.setattr(bench.time, 'monotonic', lambda: next(times))
    with pytest.raises(TimeoutError):
        bench.benchmark('a' * 40, deals=4, budget=2)


def test_output_cannot_replace_prior_evidence(tmp_path, monkeypatch):
    path = tmp_path / 'prior.json'
    path.write_text('original')
    monkeypatch.setattr(sys, 'argv', ['robustness', '--champion', 'a' * 40, '--output', str(path)])
    with pytest.raises(SystemExit):
        bench.main()
    assert path.read_text() == 'original'
