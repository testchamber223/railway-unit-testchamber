"""Test suite runner (core/suite.py) on the demo coach, units and pack.

DEMONSTRATION inputs only (every coach / unit value and every pack value is an
assumption); the tests check the plumbing and that the physics answers stay
sensible, not any real unit.
"""

import pytest

from core.coach_card import load_coach_card
from core.suite import SUITES, UNIT_TESTS, run_suite, save
from core.unit import load_unit_card


@pytest.fixture(scope="module")
def demo():
    return run_suite(load_coach_card("demo_intercity_coach"), load_unit_card("demo_roof_unit"),
                     ["UIC", "EN"], pack="demo_pack")


def test_every_test_of_both_standards_runs(demo):
    names = [r.procedure for r in demo.rows]
    assert names == list(UNIT_TESTS) + list(SUITES["UIC"]) + list(SUITES["EN"])
    assert all(r.verdict in ("PASS", "FAIL", "INVALID") for r in demo.rows)


def test_one_standard_only():
    res = run_suite(load_coach_card("demo_intercity_coach"), load_unit_card("demo_roof_unit"),
                    ["UIC"], pack="demo_pack")
    assert [r.procedure for r in res.rows] == list(UNIT_TESTS) + list(SUITES["UIC"])
    assert all("EN 13129" not in r.standard for r in res.rows)


def test_k_value_test_recovers_the_card_k_value(demo):
    row = next(r for r in demo.rows if r.procedure == "k_value_uic553_1")
    assert row.verdict == "PASS"
    assert row.result.measurements["k_value"].value == pytest.approx(1.2, rel=0.01)


def test_unit_capacity_matches_its_card(demo):
    row = next(r for r in demo.rows if r.procedure == "unit_capacity_rating")
    assert row.verdict == "PASS"
    assert row.result.measurements["capacity_gross_W"].value == pytest.approx(40e3, rel=0.05)


def test_assumptions_are_reported(demo):
    assert "E-070" in demo.assumed and "ASSUMED (demo pack)" in demo.assumed["E-070"]
    assert "E-034" in demo.assumed and "coach card" in demo.assumed["E-034"]
    assert "not certified" in demo.summary()


def test_hotter_zone_is_harder(demo):
    t = {r.procedure: r.result.measurements["cabin_T_mean"].value
         for r in demo.rows if r.procedure.startswith("comfort")}
    assert t["comfort_en13129_zone1"] > t["comfort_uic553_1_zone1"] > t["comfort_uic553_1_zone2"]


def test_undersized_unit_fails_and_without_pack_tests_do_not_run(tmp_path):
    small = run_suite(load_coach_card("demo_intercity_coach"),
                      load_unit_card("kaeser_noske_dhf14_demo"), ["EN"], pack="demo_pack")
    assert {r.verdict for r in small.rows if r.procedure != "unit_capacity_rating"} == {"FAIL"}
    bare = run_suite(load_coach_card("demo_intercity_coach"),
                     load_unit_card("kaeser_noske_dhf14_demo"), ["EN"])
    assert {r.verdict for r in bare.rows} == {"NOT RUN"}
    folder = save(small, tmp_path / "out")
    assert (folder / "summary.txt").exists() and (folder / "results.csv").exists()


def test_unknown_standard_is_refused():
    with pytest.raises(ValueError, match="standards"):
        run_suite(load_coach_card("demo_intercity_coach"), load_unit_card("demo_roof_unit"),
                  ["ASHRAE"])
