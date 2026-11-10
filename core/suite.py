"""Test suite: run every standard test for one coach + one unit in one call.

    python -m core.suite --coach demo_intercity_coach --unit demo_roof_unit \
        --standards UIC EN --pack demo_pack

The user picks the standards (UIC 553 / 553-1, EN 13129, or both); each test
still follows exactly one standard (core.procedures refuses mixed files).
The unit capacity test (EN 14511-3, unit test room) runs whichever standards
are chosen, because it checks the unit itself.

Inputs, in order of precedence (later wins):
    evidence.csv  <  assumption pack (core.assumptions)  <  coach card
so a value from the uploaded datasheet always beats an assumed one, and every
value that is not from evidence.csv is labelled in each TestResult.

Each test ends as
    PASS     every acceptance criterion met, test conditions held;
    FAIL     at least one acceptance criterion missed;
    INVALID  the criteria were met but the virtual facility could not hold the
             test conditions (e.g. chamber capacity E-065 exceeded) -- the
             result cannot be used, whatever the unit did;
    NOT RUN  an input is missing or the model refused inconsistent data. A test that ran on ASSUMED inputs says so: the verdict shows
what the unit would do IF those assumptions hold, not a certified result.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

from core.assumptions import apply_pack, load_pack
from core.coach_card import CoachCard, load_coach_card, load_coach_from_card
from core.procedures import ProcedureError, TestResult, run_procedure
from core.unit import UnitCard, load_unit_card
from evidence.registry import EvidenceError, MissingEvidenceError, Registry

RESULTS_DIR = Path(__file__).parents[1] / "results"

# standard key -> procedures (files in procedures/)
SUITES: dict[str, tuple[str, ...]] = {
    "UIC": ("k_value_uic553_1", "comfort_uic553_1_zone1", "comfort_uic553_1_zone2"),
    "EN": ("pulldown_cooling", "comfort_en13129_zone1", "comfort_en13129_zone2"),
}
UNIT_TESTS: tuple[str, ...] = ("unit_capacity_rating",)
STANDARD_NAMES = {"UIC": "UIC 553 / UIC 553-1", "EN": "EN 13129"}


@dataclass
class SuiteRow:
    procedure: str
    standard: str
    verdict: str                      # PASS | FAIL | INVALID | NOT RUN
    headline: str                     # key measurement(s) in one line
    reason: str = ""                  # why NOT RUN / FAIL
    n_assumed: int = 0
    result: TestResult | None = None


@dataclass
class SuiteResult:
    coach: str
    unit: str
    standards: list[str]
    pack: str | None
    rows: list[SuiteRow] = field(default_factory=list)
    coach_open: list[tuple[str, str]] = field(default_factory=list)
    unit_open: list[tuple[str, str]] = field(default_factory=list)
    run_at: str = field(default_factory=lambda: dt.datetime.now().isoformat(timespec="seconds"))

    @property
    def assumed(self) -> dict[str, str]:
        """Every assumed / overridden input used by any test: id -> label."""
        out: dict[str, str] = {}
        for row in self.rows:
            if row.result is None:
                continue
            for u in row.result.assumptions:
                out.setdefault(u.id, f"{u.name} = {u.value} {u.unit}"
                               + (f" [{u.override}]" if u.override else f" [{u.status}]"))
        return dict(sorted(out.items()))

    def table(self) -> str:
        w = max(len(r.procedure) for r in self.rows)
        lines = [f"{'test':{w}}  {'standard':22}  verdict  key result",
                 f"{'-' * w}  {'-' * 22}  -------  ----------"]
        for r in self.rows:
            lines.append(f"{r.procedure:{w}}  {r.standard[:22]:22}  {r.verdict:7}  "
                         f"{r.headline}{'  -- ' + r.reason if r.reason else ''}")
        return "\n".join(lines)

    def summary(self) -> str:
        n = {v: sum(r.verdict == v for r in self.rows)
             for v in ("PASS", "FAIL", "INVALID", "NOT RUN")}
        head = [f"Test suite: coach '{self.coach}', unit '{self.unit}'",
                f"standards: {', '.join(STANDARD_NAMES[s] for s in self.standards)}; "
                f"assumption pack: {self.pack or 'none'}; run {self.run_at}",
                f"{n['PASS']} PASS, {n['FAIL']} FAIL, {n['INVALID']} INVALID, "
                f"{n['NOT RUN']} NOT RUN", ""]
        tail = ["", f"Inputs that are ASSUMED or overridden ({len(self.assumed)}):"]
        tail += [f"  {k}: {v}" for k, v in self.assumed.items()]
        if self.assumed:
            tail += ["", "These results show what the unit would do IF the assumed inputs "
                         "hold; they are not certified test results."]
        return "\n".join(head) + self.table() + "\n".join(tail)


def _headline(res: TestResult) -> str:
    parts = []
    for m in list(res.measurements.values())[:3]:
        parts.append(f"{m.name} = {m.value:.4g} {m.unit}")
    return "; ".join(parts)


def _fail_reason(res: TestResult) -> str:
    bad = [f"{c.name}: {c.measured:.4g} vs {c.rule}" for c in res.criteria if not c.passed]
    return "; ".join(bad + res.validity)


def run_suite(coach_card: CoachCard, unit_card: UnitCard, standards: list[str],
              pack: str | Path | None = None, evidence: Registry | None = None,
              sensors: str = "evidence", seed: int | None = 0) -> SuiteResult:
    """Run the unit test plus every procedure of the chosen standards."""
    unknown = [s for s in standards if s not in SUITES]
    if unknown or not standards:
        raise ValueError(f"standards must be chosen from {list(SUITES)}, got {standards}")
    reg = evidence if evidence is not None else Registry()
    pack_name = None
    if pack is not None:
        p = load_pack(pack)
        reg, pack_name = apply_pack(p, reg), p.name
    out = SuiteResult(coach_card.name, unit_card.name, list(standards), pack_name,
                      coach_open=coach_card.open_items(), unit_open=unit_card.open_items())
    coach, coach_error = None, ""
    try:
        loaded = load_coach_from_card(coach_card, reg)
        coach, reg = loaded.coach, loaded.evidence
    except (MissingEvidenceError, EvidenceError) as exc:
        coach_error = str(exc)

    plan = [(name, "EN 14511-3 (unit)") for name in UNIT_TESTS]
    for s in standards:
        plan += [(name, STANDARD_NAMES[s]) for name in SUITES[s]]
    for name, std in plan:
        try:
            res = run_procedure(name, coach=coach, unit_card=unit_card, evidence=reg,
                                sensors=sensors, seed=seed)
        except ProcedureError as exc:
            problems = getattr(exc, "problems", None) or [str(exc)]
            reason = coach_error if (coach is None and coach_error) else "; ".join(problems[:3])
            out.rows.append(SuiteRow(name, std, "NOT RUN", "", reason))
            continue
        except (ValueError, ArithmeticError) as exc:   # model refused inconsistent inputs
            out.rows.append(SuiteRow(name, std, "NOT RUN", "",
                                     f"model error: {type(exc).__name__}: {exc}"))
            continue
        if res.passed:
            verdict = "PASS"
        elif all(c.passed for c in res.criteria) and res.validity:
            verdict = "INVALID"
        else:
            verdict = "FAIL"
        out.rows.append(SuiteRow(name, res.standard, verdict, _headline(res),
                                 "" if res.passed else _fail_reason(res),
                                 len(res.assumptions), res))
    return out


def save(result: SuiteResult, folder: Path | None = None) -> Path:
    """Write summary.txt, results.csv and one detail file per test; return the folder."""
    stamp = result.run_at.replace(":", "").replace("-", "")
    folder = folder or RESULTS_DIR / f"{stamp}_{result.unit.split()[0]}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.txt").write_text(result.summary() + "\n", encoding="utf-8")
    with (folder / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test", "standard", "verdict", "key_result", "reason", "assumed_inputs"])
        for r in result.rows:
            w.writerow([r.procedure, r.standard, r.verdict, r.headline, r.reason, r.n_assumed])
    for r in result.rows:
        if r.result is not None:
            (folder / f"{r.procedure}.txt").write_text(r.result.summary() + "\n",
                                                       encoding="utf-8")
    return folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the standard test suite for a coach + unit.")
    ap.add_argument("--coach", required=True, help="coach card id (data/coaches) or path")
    ap.add_argument("--unit", required=True, help="unit card id (data/units) or path")
    ap.add_argument("--standards", nargs="+", default=["UIC", "EN"], choices=list(SUITES))
    ap.add_argument("--pack", default=None, help="assumption pack (data/assumptions)")
    ap.add_argument("--sensors", default="evidence", choices=["ideal", "evidence"])
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args(argv)
    result = run_suite(load_coach_card(a.coach), load_unit_card(a.unit), a.standards,
                       pack=a.pack, sensors=a.sensors)
    print(result.summary())
    if not a.no_save:
        print(f"\nsaved to {save(result)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
