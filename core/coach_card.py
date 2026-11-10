"""Coach card: the coach datasheet a user uploads (data/coaches/<coach_id>.yaml).

A coach card is the coach's counterpart of the unit card (core.unit.UnitCard):
every entry carries its value, unit and provenance

    interior_length: {value: 24.0, unit: m, source: "GA drawing 123", page: 2, status: datasheet}

and status is one of datasheet | standard | literature | assumption. Only an
assumption may have an empty value or no source.

How it reaches the model: each filled field replaces the matching evidence row
of the reference coach (data/reference_coach.yaml, rows E-002, E-030, E-031,
E-034..E-041, E-093..E-095) through Registry.with_overrides, labelled with the
card name, the field's status and its source. So nothing in the physics code
changes, and every TestResult lists exactly which coach values came from the
uploaded card and how sure they are.

Fields the card leaves out (or leaves empty) fall back to whatever the
registry holds (e.g. an assumption pack, core.assumptions); if that is empty
too, load_coach_from_card() refuses and lists the missing fields by name.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from core.coach import DEFAULT_COACH_YAML, CoachDefinition, load_coach_definition
from core.unit import CardField
from evidence.registry import MissingEvidenceError, Registry

COACHES_DIR = Path(__file__).parents[1] / "data" / "coaches"

# card field -> (evidence row it replaces, SI unit of that row, what it is)
COACH_CARD_FIELDS: dict[str, tuple[str, str, str]] = {
    "k_value": ("E-002", "W/m2K", "overall heat transfer coefficient of the body (UIC 553-1)"),
    "interior_length": ("E-034", "m", "inside length (air volume)"),
    "interior_width": ("E-035", "m", "inside width (air volume)"),
    "interior_height": ("E-036", "m", "inside height (air volume)"),
    "exterior_length": ("E-093", "m", "outside length (solar areas)"),
    "exterior_width": ("E-094", "m", "outside width (solar areas)"),
    "exterior_height": ("E-095", "m", "outside height (solar areas)"),
    "envelope_area_Ae": ("E-037", "m2", "outside developed surface Ae incl. roof"),
    "glazing_area_per_side": ("E-038", "m2", "window area on one side"),
    "seats": ("E-039", "-", "number of seats (design passengers)"),
    "heat_capacity": ("E-040", "J/K", "effective heat capacity, air + interior mass"),
    "equipment_load": ("E-041", "W", "heat from equipment inside the cabin"),
    "glazing_g_value": ("E-031", "-", "glass total solar energy transmittance"),
    "solar_absorptance": ("E-030", "-", "solar absorptance of the painted body"),
}

# accepted units on a coach card -> (SI unit, factor)
_TO_SI: dict[str, tuple[str, float]] = {
    "m": ("m", 1.0), "mm": ("m", 1e-3), "cm": ("m", 1e-2),
    "m2": ("m2", 1.0),
    "W/m2K": ("W/m2K", 1.0),
    "W": ("W", 1.0), "kW": ("W", 1e3),
    "J/K": ("J/K", 1.0), "kJ/K": ("J/K", 1e3), "MJ/K": ("J/K", 1e6),
    "-": ("-", 1.0), "%": ("-", 1e-2),
}

# plausibility limits in SI (catch typing errors such as mm entered as m);
# deliberately wide -- they reject nonsense, they do not judge a design.
_PLAUSIBLE: dict[str, tuple[float, float]] = {
    "k_value": (0.2, 5.0),
    "interior_length": (2.0, 40.0), "interior_width": (1.5, 4.0),
    "interior_height": (1.5, 4.0),
    "exterior_length": (2.0, 40.0), "exterior_width": (1.5, 4.0),
    "exterior_height": (1.5, 5.0),
    "envelope_area_Ae": (20.0, 1000.0), "glazing_area_per_side": (0.0, 100.0),
    "seats": (1.0, 300.0), "heat_capacity": (1e4, 1e9), "equipment_load": (0.0, 1e5),
    "glazing_g_value": (0.0, 1.0), "solar_absorptance": (0.0, 1.0),
}


class CoachCard(BaseModel):
    """Datasheet card of a coach (schema of data/coaches/<coach_id>.yaml)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    coach_id: str
    name: str
    notes: str = ""
    k_value: CardField | None = None
    interior_length: CardField | None = None
    interior_width: CardField | None = None
    interior_height: CardField | None = None
    exterior_length: CardField | None = None
    exterior_width: CardField | None = None
    exterior_height: CardField | None = None
    envelope_area_Ae: CardField | None = None
    glazing_area_per_side: CardField | None = None
    seats: CardField | None = None
    heat_capacity: CardField | None = None
    equipment_load: CardField | None = None
    glazing_g_value: CardField | None = None
    solar_absorptance: CardField | None = None

    @model_validator(mode="after")
    def _check(self) -> CoachCard:
        problems = []
        for name, (_, si, _) in COACH_CARD_FIELDS.items():
            f = getattr(self, name)
            if f is None or f.value is None:
                continue
            if f.unit not in _TO_SI or _TO_SI[f.unit][0] != si:
                problems.append(f"{name}: unit {f.unit!r} cannot be converted to {si}")
                continue
            if not isinstance(f.value, int | float):
                problems.append(f"{name}: expected a number, got {f.value!r}")
                continue
            v = self.si(name)
            lo, hi = _PLAUSIBLE[name]
            if not lo <= v <= hi:
                problems.append(f"{name}: {f.value} {f.unit} = {v:g} {si} is outside the "
                                f"plausible range {lo:g}..{hi:g} {si} (typing error?)")
        for inner, outer in (("interior_length", "exterior_length"),
                             ("interior_width", "exterior_width"),
                             ("interior_height", "exterior_height")):
            a, b = self.si(inner), self.si(outer)
            if a is not None and b is not None and a > b:
                problems.append(f"{inner} ({a:g} m) is larger than {outer} ({b:g} m)")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def si(self, name: str) -> float | None:
        """Value of field ``name`` in SI units (None if absent or empty)."""
        f = getattr(self, name)
        if f is None or f.value is None:
            return None
        return float(f.value) * _TO_SI[f.unit][1]

    def filled(self) -> dict[str, CardField]:
        """Fields that carry a value."""
        return {n: getattr(self, n) for n in COACH_CARD_FIELDS
                if getattr(self, n) is not None and getattr(self, n).value is not None}

    def open_items(self) -> list[tuple[str, str]]:
        """Fields missing, empty, or only assumed: [(field, reason)]."""
        items = []
        for name, (eid, _, what) in COACH_CARD_FIELDS.items():
            f = getattr(self, name)
            if f is None or f.value is None:
                items.append((name, f"not on the card ({what}; falls back to {eid})"))
            elif f.status == "assumption":
                items.append((name, f"assumption ({f.value} {f.unit})"))
        return items

    def label(self, name: str) -> str:
        """Provenance label for the override of field ``name``."""
        f = getattr(self, name)
        where = f" -- {f.source}" + (f", p. {f.page}" if f.page else "") if f.source else ""
        return f"coach card '{self.name}': {f.status}{where}"

    def apply(self, evidence: Registry) -> Registry:
        """``evidence`` with every filled card field written over its coach row."""
        reg = evidence
        for name in self.filled():
            eid = COACH_CARD_FIELDS[name][0]
            reg = reg.with_overrides({eid: self.si(name)}, label=self.label(name))
        return reg


def load_coach_card(path_or_id: Path | str) -> CoachCard:
    """Load and validate a coach card from a path or a coach id in data/coaches/."""
    path = Path(path_or_id)
    if not path.suffix:
        path = COACHES_DIR / f"{path_or_id}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return CoachCard.model_validate(data)


@dataclass(frozen=True)
class LoadedCoach:
    card: CoachCard
    coach: CoachDefinition
    evidence: Registry          # registry with the card's (and any pack's) values


def load_coach_from_card(card: CoachCard, evidence: Registry | None = None) -> LoadedCoach:
    """Build the coach model from a card on top of ``evidence``.

    Raises:
        MissingEvidenceError: coach values neither on the card nor in ``evidence``;
            the message names the card fields to fill.
    """
    reg = card.apply(evidence if evidence is not None else Registry())
    try:
        coach = load_coach_definition(DEFAULT_COACH_YAML, evidence=reg)
    except MissingEvidenceError as exc:
        by_id = {eid: name for name, (eid, _, _) in COACH_CARD_FIELDS.items()}
        names = [by_id.get(i, i) for i in exc.ids]
        raise MissingEvidenceError(
            exc.ids, f"coach card '{card.name}': fill {', '.join(names)} "
                     f"(evidence rows {', '.join(exc.ids)} are empty too)") from exc
    coach = CoachDefinition(**{**coach.__dict__, "name": card.name})
    return LoadedCoach(card, coach, reg)
