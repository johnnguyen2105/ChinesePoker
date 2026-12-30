"""Experimental shortlist and opt-in full-search tie breaking."""

from time import perf_counter

import numpy as np

from .decision_guard import verified_decision
from .monte_carlo_optimizer import DEFAULT_BUDGET, _checked_utilities, optimize, validate_search
from .tradeoff_evaluator import shortlist


DEFAULT_SHORTLIST_SIZE = 96


def _stable_full(layouts, mixture, rng, sampled):
    if sampled is None:
        raise ValueError('Stable ties require supplied scenarios')
    budget, sample = validate_search(layouts.rules, mixture, DEFAULT_BUDGET, sampled=sampled)
    totals, _ = _checked_utilities(layouts, sample)
    leaders = np.flatnonzero(totals == totals.max())
    # With common count and mean, minimizing sum of squares minimizes variance.
    # Accumulate one table at a time to bound memory even on an all-layout tie.
    strengths = layouts.strengths[leaders]
    squares = np.zeros(len(leaders), dtype=np.int64)
    for table in sample:
        wins = (strengths[:, None, :] >= table).sum(axis=(1, 2))
        squares += wins * wins
    chosen = leaders[squares.argmin()]
    # The optimizer is stable. Put the preferred leader first, keeping all candidates.
    order = np.arange(len(layouts.ids))
    order[0], order[chosen] = chosen, 0
    decision = optimize(layouts.take(order), mixture, rng, sampled=sample)
    return verified_decision(layouts.hand, layouts.rules, decision, budget, legal_count=len(order))


def decide(layouts, mixture, rng, sampled, *, shortlist_size=DEFAULT_SHORTLIST_SIZE, fallback=True,
           stable_ties=False):
    """Keep the guarded shortlist as default. Stable ties uses the full legal set."""
    if type(stable_ties) is not bool:
        raise ValueError('Expected boolean stable_ties')
    started = perf_counter()
    if stable_ties:
        if shortlist_size != DEFAULT_SHORTLIST_SIZE or fallback is not True:
            raise ValueError('Stable ties cannot be combined with shortlist options')
        decision = _stable_full(layouts, mixture, rng, sampled)
        decision.seconds = perf_counter() - started
        return decision
    indices = shortlist(layouts, shortlist_size, columnwise_distances=True)
    decision = optimize(layouts.take(indices), mixture, rng, sampled=sampled)
    if (fallback and sampled is not None and len(indices) < len(layouts.ids)
            and decision.expected_wins < 9):
        # One scored comparison changes the sample mean by 1 / number of tables.
        # Allow rounding in the empirical CDF scores used by the optimizer.
        if (not decision.runners
                or decision.expected_wins - decision.runners[0]['expected_wins'] <= 1 / decision.scenarios + 1e-12):
            decision = optimize(layouts, mixture, rng, sampled=sampled)
    decision.seconds = perf_counter() - started
    return decision
