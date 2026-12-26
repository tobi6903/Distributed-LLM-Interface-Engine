"""The simulator and the length predictor."""
from pathlib import Path

import pytest

from bench.loadgen import make_specs
from bench.simulate import CostModel, simulate
from gateway.predictor import LengthPredictor


class Flat(CostModel):
    """Fixed costs, so results can be worked out by hand."""

    def __init__(self):
        pass

    def decode(self, batch, longest):
        return 1.0

    def prefill(self, tokens):
        return 2.0

    def prompt_tokens(self, words):
        return words


def test_one_request_takes_prefill_plus_one_step_per_extra_token():
    specs = make_specs(1, 1.0, "short", 0)
    record = simulate("round-robin", specs, Flat(), workers=1)[0]
    assert record["first"] - record["arrived"] == pytest.approx(2.0)
    assert record["end"] - record["first"] == pytest.approx(specs[0].max_tokens - 1)


@pytest.mark.parametrize("policy", ["round-robin", "least-connections", "least-queue", "load-aware",
                                    "oracle"])
def test_every_policy_finishes_every_request_repeatably(policy):
    specs = make_specs(40, 5.0, "mixed", 3)
    first = simulate(policy, specs, Flat())
    assert all("end" in r for r in first)
    assert first == simulate(policy, specs, Flat())


def test_predictor_learns_by_prompt_size():
    predictor = LengthPredictor()
    assert predictor.predict(20, 256) == 64
    for _ in range(3):
        predictor.observe(20, 10)
        predictor.observe(600, 200)
    assert predictor.predict(25, 256) == 10 and predictor.predict(700, 256) == 200
    assert predictor.predict(700, 50) == 50


def test_surprise_keeps_the_same_lengths_in_a_different_order():
    plain, mixed = make_specs(50, 1.0, "mixed", 0), make_specs(50, 1.0, "mixed", 0, surprise=1.0)
    assert [s.prompt_words for s in plain] == [s.prompt_words for s in mixed]
    assert sorted(s.max_tokens for s in plain) == sorted(s.max_tokens for s in mixed)
    assert [s.max_tokens for s in plain] != [s.max_tokens for s in mixed]


@pytest.mark.skipif(not Path("results/profile/steps.json").exists(), reason="no measurements")
def test_fitted_costs_are_sensible():
    cost = CostModel()
    assert 0.02 < cost.decode(1, 64) < cost.decode(8, 768) < 0.3
    assert cost.prefill(50) < cost.prefill(800)


def test_a_cached_opening_is_not_read_again():
    class PerToken(Flat):
        def prefill(self, tokens):
            return float(tokens)

    specs = make_specs(2, 1e-6, "short", 0)  # far apart, so they never overlap
    records = simulate("round-robin", specs, PerToken(), workers=1, prefixes=[(1, 500)] * 2, prefix_slots=1)
    first, second = (r["first"] - r["arrived"] for r in records)
    assert (first, second) == pytest.approx((500 + specs[0].prompt_words, specs[1].prompt_words))
    assert [r["prefix_hit"] for r in records] == [False, True]
