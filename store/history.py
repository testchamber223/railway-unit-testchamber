"""Save and recall datasheet cards and test runs.

Every run is stored with exactly what produced it:

* the coach card and the unit card it used, each as a numbered version of the
  card (a saved version is never edited: changed content becomes a new
  version, identical content re-uses the old one);
* the standards, the assumption pack (name and its file text) and the sensors;
* the software version (git commit) and a fingerprint of evidence/evidence.csv;
* every test's verdict, key result, reason and full detail text.

A stored run can be re-run from its saved cards (``load_card_model``), and two
runs can be compared test by test and field by field. Nothing here computes
physics; results come from core.suite.run_suite as they are.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import sqlalchemy as sa
import yaml

from core.assumptions import PACKS_DIR
from core.coach_card import CoachCard
from core.suite import SuiteResult
from core.unit import UnitCard
from store.db import ROOT, cards, run_results, runs

EVIDENCE_CSV = ROOT / "evidence" / "evidence.csv"
VERDICTS = ("PASS", "FAIL", "INVALID", "NOT RUN")


# --------------------------------------------------------------------------- cards

@dataclass(frozen=True)
class CardRecord:
    id: int
    kind: str                 # coach | unit
    card_id: str
    version: int
    name: str
    yaml_text: str
    sha256: str
    uploaded_by: str
    uploaded_at: dt.datetime
    note: str = ""

    @property
    def label(self) -> str:
        return f"{self.name} · v{self.version}"


def kind_of(card: CoachCard | UnitCard) -> str:
    return "coach" if isinstance(card, CoachCard) else "unit"


def _card_id(card: CoachCard | UnitCard) -> str:
    return card.coach_id if isinstance(card, CoachCard) else card.unit_id


def card_text(card: CoachCard | UnitCard) -> str:
    """The card as YAML: every field with its value, unit, source, page and status."""
    return yaml.safe_dump(card.model_dump(mode="json", exclude_none=True), sort_keys=False,
                          allow_unicode=True)


def card_fingerprint(card: CoachCard | UnitCard) -> str:
    """sha256 of the card CONTENT (independent of comments or key order in the file)."""
    canon = json.dumps(card.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _card_rec(row) -> CardRecord:
    m = row._mapping
    return CardRecord(**{k: m[k] for k in CardRecord.__dataclass_fields__})


def save_card(engine: sa.Engine, card: CoachCard | UnitCard, by: str, note: str = "",
              yaml_text: str | None = None) -> CardRecord:
    """Store the card as its next version; identical content returns the existing version.

    ``yaml_text`` keeps the uploaded file as it was (with its comments); without
    it the card is written out by ``card_text``.
    """
    by = (by or "").strip()
    if not by:
        raise ValueError("say who is saving the card (a name)")
    kind, cid, sha = kind_of(card), _card_id(card), card_fingerprint(card)
    same = sa.select(cards).where(cards.c.kind == kind, cards.c.card_id == cid,
                                  cards.c.sha256 == sha)
    for attempt in range(2):            # a second try if a team mate saved at the same moment
        with engine.begin() as c:
            row = c.execute(same).first()
            if row is not None:
                return _card_rec(row)
            last = c.execute(sa.select(sa.func.max(cards.c.version)).where(
                cards.c.kind == kind, cards.c.card_id == cid)).scalar()
            try:
                c.execute(cards.insert().values(
                    kind=kind, card_id=cid, version=(last or 0) + 1, name=card.name,
                    yaml_text=yaml_text if yaml_text is not None else card_text(card),
                    sha256=sha, uploaded_by=by, uploaded_at=dt.datetime.now(dt.UTC),
                    note=note or ""))
            except sa.exc.IntegrityError:
                if attempt:
                    raise
                continue
        with engine.connect() as c:
            return _card_rec(c.execute(same).one())
    raise RuntimeError("unreachable")


def get_card(engine: sa.Engine, card_pk: int) -> CardRecord:
    with engine.connect() as c:
        return _card_rec(c.execute(sa.select(cards).where(cards.c.id == card_pk)).one())


def latest_cards(engine: sa.Engine, kind: str) -> list[CardRecord]:
    """The newest version of every saved card of one kind, by name."""
    newest = (sa.select(cards.c.card_id, sa.func.max(cards.c.version).label("v"))
              .where(cards.c.kind == kind).group_by(cards.c.card_id).subquery())
    q = (sa.select(cards).join(newest, sa.and_(cards.c.card_id == newest.c.card_id,
                                               cards.c.version == newest.c.v))
         .where(cards.c.kind == kind).order_by(cards.c.name))
    with engine.connect() as c:
        return [_card_rec(r) for r in c.execute(q)]


def card_versions(engine: sa.Engine, kind: str, card_id: str) -> list[CardRecord]:
    q = (sa.select(cards).where(cards.c.kind == kind, cards.c.card_id == card_id)
         .order_by(cards.c.version.desc()))
    with engine.connect() as c:
        return [_card_rec(r) for r in c.execute(q)]


def load_card_model(rec: CardRecord) -> CoachCard | UnitCard:
    """The saved card, validated again by the same model the software uses."""
    data = yaml.safe_load(rec.yaml_text) or {}
    return (CoachCard if rec.kind == "coach" else UnitCard).model_validate(data)


def card_diff(a: CardRecord, b: CardRecord) -> list[tuple[str, str, str]]:
    """Fields whose content differs between two saved cards: [(field, in a, in b)]."""
    da, db = (load_card_model(r).model_dump(mode="json") for r in (a, b))

    def show(v) -> str:
        if isinstance(v, dict):
            val = "" if v.get("value") is None else f"{v.get('value')} {v.get('unit', '')}".strip()
            return f"{val or '(empty)'} [{v.get('status', '')}]"
        return "(absent)" if v is None else str(v)

    return [(k, show(da.get(k)), show(db.get(k)))
            for k in sorted(set(da) | set(db)) if da.get(k) != db.get(k)]


# ---------------------------------------------------------------------- provenance

def software_commit() -> str:
    """Git commit of the running code ('+changes' when files differ from it)."""
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty=+changes"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    git = ROOT / ".git"                     # no git program: read the files directly
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head[:12]
        ref = head.split(None, 1)[1]
        if (git / ref).exists():
            return (git / ref).read_text().strip()[:12]
        for line in (git / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0][:12]
    except OSError:
        pass
    return "unknown"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else ""


# --------------------------------------------------------------------------- runs

@dataclass(frozen=True)
class RunSummary:
    id: int
    created_at: dt.datetime
    run_by: str
    title: str
    coach: str
    unit: str
    standards: list[str]
    assumption_pack: str | None
    counts: dict[str, int]


@dataclass(frozen=True)
class TestRow:
    position: int
    procedure: str
    standard: str
    verdict: str
    headline: str
    reason: str
    n_assumed: int
    detail: str


@dataclass(frozen=True)
class RunRecord:
    id: int
    created_at: dt.datetime
    run_by: str
    title: str
    coach_card: CardRecord
    unit_card: CardRecord
    standards: list[str]
    assumption_pack: str | None
    pack_yaml: str | None
    sensors: str
    software_commit: str
    evidence_sha256: str
    counts: dict[str, int]
    tests: list[TestRow] = field(default_factory=list)

    @property
    def evidence_changed(self) -> bool:
        """evidence.csv differs now from when this run was made."""
        return file_sha256(EVIDENCE_CSV) != self.evidence_sha256

    @property
    def pack_changed(self) -> bool:
        """The assumption pack file differs now (or is gone) from when this run was made."""
        if not self.assumption_pack:
            return False
        p = PACKS_DIR / f"{self.assumption_pack}.yaml"
        return not p.exists() or p.read_text(encoding="utf-8") != (self.pack_yaml or "")


def save_run(engine: sa.Engine, result: SuiteResult, coach: CoachCard, unit: UnitCard,
             by: str, pack: str | None = None, sensors: str = "evidence",
             title: str = "", coach_yaml: str | None = None,
             unit_yaml: str | None = None) -> int:
    """Store a finished run (and the card versions it used); return the run number.

    ``pack`` is the assumption pack id given to run_suite (file name in
    data/assumptions); its file text is stored with the run.
    """
    by = (by or "").strip()
    if not by:
        raise ValueError("say who made the run (a name)")
    c_rec = save_card(engine, coach, by, yaml_text=coach_yaml)
    u_rec = save_card(engine, unit, by, yaml_text=unit_yaml)
    pack_file = PACKS_DIR / f"{pack}.yaml" if pack else None
    pack_yaml = (pack_file.read_text(encoding="utf-8")
                 if pack_file is not None and pack_file.exists() else None)
    n = {v: sum(r.verdict == v for r in result.rows) for v in VERDICTS}
    with engine.begin() as c:
        run_id = c.execute(runs.insert().values(
            created_at=dt.datetime.now(dt.UTC), run_by=by, title=title or "",
            coach_card=c_rec.id, unit_card=u_rec.id, standards=list(result.standards),
            assumption_pack=pack, pack_yaml=pack_yaml, sensors=sensors,
            software_commit=software_commit(), evidence_sha256=file_sha256(EVIDENCE_CSV),
            n_pass=n["PASS"], n_fail=n["FAIL"], n_invalid=n["INVALID"],
            n_not_run=n["NOT RUN"]).returning(runs.c.id)).scalar_one()
        if result.rows:
            c.execute(run_results.insert(), [
                {"run_id": run_id, "position": i, "procedure": r.procedure,
                 "standard": r.standard, "verdict": r.verdict, "headline": r.headline or "",
                 "reason": r.reason or "", "n_assumed": int(r.n_assumed or 0),
                 "detail": r.result.summary() if r.result is not None else ""}
                for i, r in enumerate(result.rows, start=1)])
    return int(run_id)


def _counts(m) -> dict[str, int]:
    return {"PASS": m["n_pass"], "FAIL": m["n_fail"], "INVALID": m["n_invalid"],
            "NOT RUN": m["n_not_run"]}


def run_people(engine: sa.Engine) -> list[str]:
    with engine.connect() as c:
        return [r[0] for r in c.execute(sa.select(runs.c.run_by).distinct()
                                        .order_by(runs.c.run_by))]


def list_runs(engine: sa.Engine, run_by: str | None = None, search: str = "",
              limit: int = 200) -> list[RunSummary]:
    """Newest first; ``search`` matches the title, the coach or the unit name."""
    co, un = cards.alias("co"), cards.alias("un")
    q = (sa.select(runs, co.c.name.label("coach_name"), co.c.version.label("coach_v"),
                   un.c.name.label("unit_name"), un.c.version.label("unit_v"))
         .join(co, runs.c.coach_card == co.c.id).join(un, runs.c.unit_card == un.c.id)
         .order_by(runs.c.created_at.desc(), runs.c.id.desc()).limit(limit))
    if run_by:
        q = q.where(runs.c.run_by == run_by)
    if search.strip():
        s = f"%{search.strip().lower()}%"
        q = q.where(sa.or_(sa.func.lower(runs.c.title).like(s),
                           sa.func.lower(co.c.name).like(s), sa.func.lower(un.c.name).like(s)))
    with engine.connect() as c:
        return [RunSummary(m["id"], m["created_at"], m["run_by"], m["title"],
                           f"{m['coach_name']} · v{m['coach_v']}",
                           f"{m['unit_name']} · v{m['unit_v']}",
                           list(m["standards"]), m["assumption_pack"], _counts(m))
                for m in (r._mapping for r in c.execute(q))]


def get_run(engine: sa.Engine, run_id: int) -> RunRecord:
    with engine.connect() as c:
        m = c.execute(sa.select(runs).where(runs.c.id == run_id)).one()._mapping
        tests = [TestRow(**{k: r._mapping[k] for k in TestRow.__dataclass_fields__})
                 for r in c.execute(sa.select(run_results).where(run_results.c.run_id == run_id)
                                    .order_by(run_results.c.position))]
    return RunRecord(m["id"], m["created_at"], m["run_by"], m["title"],
                     get_card(engine, m["coach_card"]), get_card(engine, m["unit_card"]),
                     list(m["standards"]), m["assumption_pack"], m["pack_yaml"], m["sensors"],
                     m["software_commit"], m["evidence_sha256"], _counts(m), tests)


def compare_runs(a: RunRecord, b: RunRecord) -> list[dict]:
    """Test by test: verdict and key result in run a and run b, and whether they differ."""
    ta, tb = {t.procedure: t for t in a.tests}, {t.procedure: t for t in b.tests}
    order = [t.procedure for t in a.tests] + [p for p in tb if p not in ta]
    out = []
    for p in order:
        x, y = ta.get(p), tb.get(p)
        out.append({"procedure": p, "standard": (x or y).standard,
                    "verdict_a": x.verdict if x else "—", "verdict_b": y.verdict if y else "—",
                    "headline_a": x.headline if x else "", "headline_b": y.headline if y else "",
                    "changed": (x is None or y is None or x.verdict != y.verdict
                                or x.headline != y.headline)})
    return out
