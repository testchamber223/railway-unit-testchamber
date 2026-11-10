"""Assumption packs: labelled stand-in values for evidence rows still empty.

A pack (data/assumptions/<pack>.yaml) lists, for each evidence row it fills,
the value and the BASIS -- why that number was chosen and what replaces it:

    E-070: {value: 1.0, basis: "typical tender spec 30-60 min; EN 13129 value to confirm"}

apply_pack() writes them over the registry with Registry.with_overrides,
labelled "ASSUMED (<pack>): <basis>", so every TestResult lists each one as
an assumption with its reason. evidence.csv itself is never changed: when the
real value arrives it goes into evidence.csv (or a coach / unit card), and the
pack entry is deleted.

A pack never overrides a row that already holds a sourced value unless the
entry says `replace_sourced: true` (then the reason must say why).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from evidence.registry import Registry

PACKS_DIR = Path(__file__).parents[1] / "data" / "assumptions"


class PackEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float | str
    tolerance: float | None = None
    basis: str
    replace_sourced: bool = False

    @field_validator("basis")
    @classmethod
    def _basis_needed(cls, v: str) -> str:
        if len(v.strip()) < 10:
            raise ValueError("every assumed value needs a basis (why this number)")
        return v.strip()


@dataclass(frozen=True)
class AssumptionPack:
    name: str
    description: str
    entries: dict[str, PackEntry]

    def label(self, eid: str) -> str:
        return f"ASSUMED ({self.name}): {self.entries[eid].basis}"


def load_pack(path_or_name: Path | str) -> AssumptionPack:
    path = Path(path_or_name)
    if not path.suffix:
        path = PACKS_DIR / f"{path_or_name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = data.get("values") or {}
    entries = {eid: PackEntry.model_validate(v) for eid, v in raw.items()}
    return AssumptionPack(str(data.get("name", path.stem)), str(data.get("description", "")),
                          entries)


def apply_pack(pack: AssumptionPack, evidence: Registry | None = None) -> Registry:
    """``evidence`` with every pack value written over its (empty) row.

    Raises:
        ValueError: an entry targets a row that already has a sourced value
            without ``replace_sourced: true``; or an unknown evidence id.
    """
    reg = evidence if evidence is not None else Registry()
    problems = []
    for eid, e in pack.entries.items():
        try:
            rec = reg.get(eid).record
        except KeyError:
            problems.append(f"{eid}: unknown evidence id")
            continue
        sourced = rec.value is not None and str(rec.status) != "assumption" and not rec.override
        if sourced and not e.replace_sourced:
            problems.append(f"{eid} ({rec.name}) already has a sourced value {rec.value} "
                            f"{rec.unit}; the pack must not replace it")
    if problems:
        raise ValueError(f"assumption pack '{pack.name}': " + "; ".join(problems))
    for eid, e in pack.entries.items():
        value = {"value": e.value, "tolerance": e.tolerance} if e.tolerance is not None \
            else e.value
        reg = reg.with_overrides({eid: value}, label=pack.label(eid))
    return reg
