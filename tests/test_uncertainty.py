"""Tiny deterministic fixtures for the development-only full-search tie-break."""
from dataclasses import replace
import sys

import numpy as np
import pytest

from agents import research_candidate
from agents.decision_guard import DecisionRejected
from agents.opponent_simulator import DEFAULT_MIXTURE
from evaluation import uncertainty
from game.hand_ranking import Rules
from game.layout import enumerate_layouts


@pytest.fixture(scope='module')
def tradeoff():
    pool = enumerate_layouts(tuple(range(13)), Rules())
    pair = pool.take(np.searchsorted(pool.ids, [504, 2520]))
    a, b = pair.strengths
    assert a[0] < b[0] and a[1] == b[1] and a[2] > b[2]
    weak = np.minimum(a, b)
    sample = np.array([[a, weak, weak], [b, np.maximum(a, b), weak]])
    sample.setflags(write=False)
    return pair, sample


def test_breaks_only_mean_ties_without_extra_draws(tradeoff, monkeypatch):
    pair, sample = tradeoff
    monkeypatch.setattr('agents.monte_carlo_optimizer.scenarios', lambda *a: pytest.fail('extra draw'))
    full, first = uncertainty.choose(pair, sample, 10, False)
    stable, second = uncertainty.choose(pair, sample, 10, True)
    assert full.table_wins == (9, 7) and stable.table_wins == (8, 8)
    assert first['sample_mean'] == second['sample_mean'] == 8
    assert first['table_sd'] == pytest.approx(2**.5) and first['mean_se'] == 1
    assert second['table_sd'] == second['mean_se'] == 0
    assert stable.layout == pair.layout(1)
    assert stable.candidate_count == stable.scenarios == 2
    assert not sample.flags.writeable
    # A third table gives the more variable layout a strict lead.
    extended = sample[[0, 1, 0]]
    winner, _ = uncertainty.choose(pair, extended, 11, True)
    assert winner.table_wins == (9, 7, 9)
    assert winner.layout == full.layout


@pytest.mark.parametrize('count', [1, 2, 512])
def test_equal_spread_preserves_original_order(tradeoff, count):
    pair, _ = tradeoff
    sample = np.tile(np.minimum(*pair.strengths), (count, 3, 1))
    result = research_candidate.decide(pair, DEFAULT_MIXTURE, None, sample, stable_ties=True)
    assert result.scenarios == count
    assert result.layout == pair.layout(0)


@pytest.mark.parametrize('count', [0, 513, None])
def test_rejects_missing_or_out_of_budget_sample_before_scoring(monkeypatch, tradeoff, count):
    pair, sample = tradeoff
    monkeypatch.setattr(research_candidate, '_checked_utilities', lambda *a: pytest.fail('unexpected scoring'))
    supplied = None if count is None else np.repeat(sample[:1], count, axis=0)
    with pytest.raises(ValueError):
        research_candidate.decide(pair, DEFAULT_MIXTURE, None, supplied, stable_ties=True)


def test_bad_partition_cannot_bypass_independent_guard(monkeypatch, tradeoff):
    pair, sample = tradeoff
    original = research_candidate.optimize
    monkeypatch.setattr(research_candidate, 'optimize',
                        lambda *a, **kw: replace(original(*a, **kw), partition_id=-1))
    with pytest.raises(DecisionRejected):
        uncertainty.choose(pair, sample, 1, True)


def test_population_differences_are_paired_before_deal_interval():
    def arm(a, b):
        return {'rows': {'reference': [a, 0, 0], 'row_focused': [0, b, 0],
                         'mixed': [0, 0, 1], 'monte_carlo': [1, 1, 1]},
                'seconds': .005, 'partition': a, 'table_sd': 1, 'duplicate_faces': 0}

    records = [{'full': arm(1, 1), 'stable': arm(a, b)} for a, b in [(0, 1), (2, 2), (3, 0), (1, 1)]]
    summary = uncertainty.summarize(records)
    assert summary['paired_rows']['n'] == 4
    assert summary['paired_rows']['mean'] == .125
    assert summary['deals_improved'] == 2 and summary['deals_worse'] == 1
    assert summary['paired_by_population']['reference']['mean'] == .5


def test_pilot_cannot_overwrite_a_previous_report(tmp_path, monkeypatch):
    output = tmp_path / 'previous.json'
    output.write_text('original')
    monkeypatch.setattr(sys, 'argv', ['pilot', '--output', str(output)])
    with pytest.raises(SystemExit):
        uncertainty.main()
    assert output.read_text() == 'original'


def test_pilot_commits_both_choices_before_scoring_and_enforces_deadline(tradeoff, monkeypatch):
    pair, sample = tradeoff
    monkeypatch.setattr(uncertainty, 'DEALS', 2)
    monkeypatch.setattr(uncertainty, 'BUDGET', 2)
    monkeypatch.setattr(uncertainty.research, '_git', lambda *args: b'a' * 40)
    monkeypatch.setattr(uncertainty.research, 'pinned_revisions', lambda *a, **kw: {})
    monkeypatch.setattr(uncertainty, 'enumerate_layouts', lambda hand, rules: pair)
    observations = [(pair.hand, sample.tolist(), seed) for seed in (123, 456)]
    monkeypatch.setattr(uncertainty.research, 'cases', lambda *args: (observations, [(1, 2), (3, 4)]))
    original = uncertainty.choose
    choices = []

    def choose(layouts, ranks, seed, stable):
        assert layouts is pair and not ranks.flags.writeable
        assert np.array_equal(ranks, sample)
        choices.append((seed, stable))
        return original(layouts, ranks, seed, stable)

    def score(hands, opponents, layout, rules):
        assert (hands, opponents) == (len(choices) - 1, len(choices))
        return {'rows': {k: [1, 2, 3] for k in (*uncertainty.research.POPULATIONS, 'mixed')},
                'duplicate_faces': 0}

    monkeypatch.setattr(uncertainty, 'choose', choose)
    monkeypatch.setattr(uncertainty.robustness, 'score_deal', score)
    report = uncertainty.pilot()
    assert choices == [(123, False), (123, True), (456, True), (456, False)]
    assert report['design']['purpose'] == 'development'
    assert report['design']['seed'] in uncertainty.research.DEVELOPMENT_SEEDS
    assert report['summary']['paired_rows']['n'] == 2
    assert all(row['paired_sample_se'] == 1 for row in report['records'])
    times = iter([0, uncertainty.MAX_SECONDS])
    monkeypatch.setattr(uncertainty, 'monotonic', lambda: next(times))
    with pytest.raises(TimeoutError):
        uncertainty.pilot()
    assert len(choices) == 4
