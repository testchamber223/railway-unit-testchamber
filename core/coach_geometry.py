"""Parametric coach geometry: coach types, doors, windows, seats, roof units, ducts.

A coach TYPE is a short recipe (data/coach_types/<type>.yaml, schema
CoachTypeParams). build_coach() turns it into an explicit CoachGeometry: every
door, window, seat group, air outlet and return grille with its position.
Everything the thermal model needs (air volume, envelope areas, glazing,
seats, passengers) is DERIVED from that geometry, so the numbers can never
contradict each other.

Coordinates (metres), right-handed:
    x  along the coach, 0 at end A (the end of roof unit 1), 0 .. length
    y  across, 0 = centre line, +y = left side when looking from end A to B
    z  up, 0 = floor level inside

Exterior = the car body; interior = the conditioned space (saloon + vestibules,
inside the walls). All template values are TYPICAL values for that kind of
coach, labelled with their basis; they are a starting point to be replaced by
the real coach's drawing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

TYPES_DIR = Path(__file__).parents[1] / "data" / "coach_types"

Side = Literal["left", "right"]
DuctType = Literal["ceiling_slots", "perforated_ceiling", "side_nozzles"]


# --------------------------------------------------------------------------
# explicit geometry
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Door:
    side: Side
    x: float              # centre, m from end A
    width: float
    height: float

    @property
    def x0(self) -> float:
        return self.x - self.width / 2

    @property
    def x1(self) -> float:
        return self.x + self.width / 2

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True)
class Window:
    side: Side
    x0: float
    x1: float
    z0: float             # sill height above the floor
    z1: float

    @property
    def area(self) -> float:
        return (self.x1 - self.x0) * (self.z1 - self.z0)


@dataclass(frozen=True)
class SeatGroup:
    """A block of seats: a transverse bay (facing seats across the aisle) or a bench."""

    kind: Literal["transverse", "longitudinal"]
    side: Side
    x0: float
    x1: float
    seats: int


@dataclass(frozen=True)
class RoofUnit:
    name: str
    x: float              # centre
    length: float
    width: float


@dataclass(frozen=True)
class Outlet:
    """A supply-air outlet: a slot segment, a perforated ceiling panel or a nozzle."""

    kind: Literal["slot", "perforated", "nozzle"]
    x0: float
    x1: float
    y: float              # lateral position of the outlet (centre for a panel)
    z: float              # height of the outlet above the floor
    unit: str             # roof unit that feeds it


@dataclass(frozen=True)
class ReturnGrille:
    x: float
    y: float
    z: float
    area: float
    unit: str


@dataclass(frozen=True)
class CoachGeometry:
    type_id: str
    name: str
    category: str
    ext_length: float
    ext_width: float
    ext_height: float     # body: floor underside to roof top (no roof units)
    int_length: float
    int_width: float
    int_height: float     # floor to ceiling
    doors: tuple[Door, ...]
    windows: tuple[Window, ...]
    seats: tuple[SeatGroup, ...]
    standing_area: float  # m2 of floor where passengers may stand
    standing_density: float   # passengers per m2 used for the design load
    units: tuple[RoofUnit, ...]
    duct_type: DuctType
    outlets: tuple[Outlet, ...]
    returns: tuple[ReturnGrille, ...]
    vestibule_length: float
    basis: dict[str, str] = field(default_factory=dict)

    # ---- derived quantities (single source of truth) ----------------------
    @property
    def air_volume(self) -> float:
        return self.int_length * self.int_width * self.int_height

    @property
    def seat_count(self) -> int:
        return sum(s.seats for s in self.seats)

    @property
    def standing_passengers(self) -> int:
        return int(math.floor(self.standing_area * self.standing_density))

    @property
    def design_passengers(self) -> int:
        return self.seat_count + self.standing_passengers

    def glazing_area(self, side: Side) -> float:
        return sum(w.area for w in self.windows if w.side == side)

    def door_area(self, side: Side) -> float:
        return sum(d.area for d in self.doors if d.side == side)

    @property
    def roof_area(self) -> float:
        return self.ext_length * self.ext_width

    @property
    def side_area(self) -> float:
        """One side wall, exterior, glazing and doors included."""
        return self.ext_length * self.ext_height

    @property
    def end_area(self) -> float:
        return self.ext_width * self.ext_height

    @property
    def envelope_area_Ae(self) -> float:
        """Exterior developed surface: roof + floor + 2 sides + 2 ends (box body)."""
        return 2 * self.roof_area + 2 * self.side_area + 2 * self.end_area

    @property
    def door_count(self) -> int:
        return len(self.doors)

    def summary(self) -> dict[str, float | int | str]:
        return {
            "type": self.name,
            "body (L x W x H), m": f"{self.ext_length:g} x {self.ext_width:g} x {self.ext_height:g}",
            "interior (L x W x H), m": f"{self.int_length:g} x {self.int_width:g} x {self.int_height:g}",
            "air volume, m3": round(self.air_volume, 1),
            "envelope Ae, m2": round(self.envelope_area_Ae, 1),
            "glazing per side, m2": round(self.glazing_area("left"), 2),
            "doors (per side x width), m": f"{self.door_count // 2} x {self.doors[0].width:g}"
            if self.doors else "0",
            "seats": self.seat_count,
            "standing passengers": self.standing_passengers,
            "design passengers": self.design_passengers,
            "roof units": len(self.units),
            "air distribution": self.duct_type.replace("_", " "),
            "supply outlets": len(self.outlets),
        }

    def card_values(self) -> dict[str, float]:
        """Values for the coach card fields that geometry determines (SI)."""
        return {
            "interior_length": self.int_length, "interior_width": self.int_width,
            "interior_height": self.int_height, "exterior_length": self.ext_length,
            "exterior_width": self.ext_width, "exterior_height": self.ext_height,
            "envelope_area_Ae": self.envelope_area_Ae,
            "glazing_area_per_side": self.glazing_area("left"),
            "seats": float(self.design_passengers),
        }


# --------------------------------------------------------------------------
# the recipe (YAML template)
# --------------------------------------------------------------------------

class _P(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BodyParams(_P):
    ext_length: float = Field(gt=5, lt=40)
    ext_width: float = Field(gt=1.5, lt=4)
    ext_height: float = Field(gt=1.5, lt=5)
    wall_thickness: float = Field(gt=0.02, lt=0.3)
    int_height: float = Field(gt=1.5, lt=4)
    end_thickness: float = Field(0.15, gt=0, lt=1)


class DoorParams(_P):
    per_side: int = Field(ge=0, le=8)
    width: float = Field(gt=0.5, lt=2.5)
    height: float = Field(gt=1.6, lt=2.5)
    layout: Literal["ends", "even"]
    end_offset: float = Field(1.2, ge=0.3, lt=5)    # 'ends': door centre from each end


class WindowParams(_P):
    pitch: float = Field(gt=0.5, lt=4)
    width: float = Field(gt=0.3, lt=3.5)
    sill: float = Field(gt=0.3, lt=1.5)
    height: float = Field(gt=0.3, lt=1.5)
    clearance: float = Field(0.25, ge=0, lt=1)       # gap kept free next to doors


class SeatParams(_P):
    layout: Literal["transverse_2+2", "longitudinal"]
    pitch: float = Field(0.9, gt=0.5, lt=1.5)        # transverse: row pitch
    seat_width: float = Field(0.45, gt=0.35, lt=0.7)  # longitudinal: width per seat
    clearance: float = Field(0.3, ge=0, lt=2)         # free floor next to doors / vestibules


class PassengerParams(_P):
    standing_density: float = Field(ge=0, le=10)      # passengers / m2 of standing floor
    aisle_width: float = Field(0.6, gt=0.3, lt=2)


class UnitParams(_P):
    count: Literal[1, 2]
    length: float = Field(gt=1, lt=6)
    width: float = Field(gt=1, lt=3.5)
    end_offset: float = Field(gt=0.5, lt=12)          # unit centre from each end (count 2)


class DuctParams(_P):
    type: DuctType
    outlet_height: float = Field(gt=1.5, lt=3.5)      # above the floor
    return_area: float = Field(0.25, gt=0.02, lt=2)   # m2 per unit


class CoachTypeParams(_P):
    type_id: str
    name: str
    category: Literal["main_line", "urban_suburban", "driver_cab"]
    standard_hint: str
    description: str
    body: BodyParams
    vestibule_length: float = Field(ge=0, lt=6)
    doors: DoorParams
    windows: WindowParams
    seats: SeatParams
    passengers: PassengerParams
    units: UnitParams
    duct: DuctParams
    basis: dict[str, str] = {}

    @model_validator(mode="after")
    def _fits(self) -> CoachTypeParams:
        b = self.body
        if b.int_height >= b.ext_height:
            raise ValueError("interior height must be below the body height")
        if self.doors.layout == "ends" and self.doors.per_side > 2:
            raise ValueError("layout 'ends' takes at most 2 doors per side")
        if self.units.count == 2 and 2 * self.units.end_offset >= b.ext_length:
            raise ValueError("the two roof units overlap")
        return self


# --------------------------------------------------------------------------
# generator
# --------------------------------------------------------------------------

def _door_positions(p: CoachTypeParams, L: float) -> list[float]:
    d = p.doors
    if d.per_side == 0:
        return []
    if d.layout == "ends":
        xs = [d.end_offset, L - d.end_offset]
        return xs[: d.per_side] if d.per_side == 1 else xs
    step = L / d.per_side
    return [step * (i + 0.5) for i in range(d.per_side)]


def _free_spans(L: float, blocked: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Intervals of [0, L] not covered by the blocked intervals."""
    spans, x = [], 0.0
    for a, b in sorted(blocked):
        if a > x:
            spans.append((x, a))
        x = max(x, b)
    if x < L:
        spans.append((x, L))
    return spans


def build_coach(p: CoachTypeParams) -> CoachGeometry:
    b = p.body
    L, W, H = b.ext_length, b.ext_width, b.ext_height
    iL, iW = L - 2 * b.end_thickness, W - 2 * b.wall_thickness
    xi0 = b.end_thickness                       # interior starts here

    # doors (same positions both sides)
    door_x = _door_positions(p, L)
    doors = tuple(Door(side, x, p.doors.width, p.doors.height)
                  for side in ("left", "right") for x in door_x)

    # windows: regular pitch in every stretch of wall free of doors and vestibules
    wp = p.windows
    blocked = [(xi0, xi0 + p.vestibule_length), (L - xi0 - p.vestibule_length, L - xi0)]
    blocked += [(x - p.doors.width / 2 - wp.clearance, x + p.doors.width / 2 + wp.clearance)
                for x in door_x]
    windows = []
    for a, c in _free_spans(L, blocked):
        span = c - a
        n = int((span + (wp.pitch - wp.width)) // wp.pitch)
        if n <= 0:
            continue
        used = n * wp.pitch - (wp.pitch - wp.width)
        start = a + (span - used) / 2
        for k in range(n):
            x0 = start + k * wp.pitch
            for side in ("left", "right"):
                windows.append(Window(side, x0, x0 + wp.width, wp.sill, wp.sill + wp.height))

    # seats
    sp = p.seats
    seat_blocked = [(0.0, xi0 + p.vestibule_length), (L - xi0 - p.vestibule_length, L)]
    seat_blocked += [(x - p.doors.width / 2 - sp.clearance, x + p.doors.width / 2 + sp.clearance)
                     for x in door_x]
    seat_spans = _free_spans(L, seat_blocked)
    seats = []
    for a, c in seat_spans:
        for side in ("left", "right"):
            if sp.layout == "transverse_2+2":
                rows = int((c - a) // sp.pitch)
                if rows:
                    seats.append(SeatGroup("transverse", side, a, a + rows * sp.pitch, 2 * rows))
            else:
                n = int((c - a) // sp.seat_width)
                if n:
                    seats.append(SeatGroup("longitudinal", side, a, a + n * sp.seat_width, n))

    # standing floor: transverse -> the aisle only; longitudinal -> between the benches;
    # plus the floor in front of every door / vestibule
    seat_depth = 0.5
    if sp.layout == "transverse_2+2":
        seated_floor = sum(g.x1 - g.x0 for g in seats if g.side == "left")
        standing = seated_floor * p.passengers.aisle_width
    else:
        seated_floor = sum(g.x1 - g.x0 for g in seats if g.side == "left")
        standing = seated_floor * (iW - 2 * seat_depth)
    seated_len = sum(c - a for a, c in seat_spans)
    standing += max(iL - seated_len, 0.0) * iW
    standing = max(standing, 0.0)

    # roof units
    up = p.units
    unit_x = [L / 2] if up.count == 1 else [up.end_offset, L - up.end_offset]
    units = tuple(RoofUnit(f"unit {i + 1}", x, up.length, up.width)
                  for i, x in enumerate(unit_x))

    # air distribution: outlets along the conditioned length, each fed by the nearest unit
    dp = p.duct
    z = dp.outlet_height
    n_seg = max(1, round(iL / 1.0))                 # about 1 m outlet segments,
    seg = iL / n_seg                                # covering the whole interior
    xs = [xi0 + i * seg for i in range(n_seg)]
    outlets = []

    def feeder(x: float) -> str:
        return min(units, key=lambda u: abs(u.x - x)).name

    for x0 in xs:
        x1 = min(x0 + seg, xi0 + iL)
        if dp.type == "ceiling_slots":
            for y in (+iW * 0.3, -iW * 0.3):
                outlets.append(Outlet("slot", x0, x1, y, z, feeder((x0 + x1) / 2)))
        elif dp.type == "perforated_ceiling":
            outlets.append(Outlet("perforated", x0, x1, 0.0, z, feeder((x0 + x1) / 2)))
        else:   # side nozzles above the windows / luggage racks
            for y in (+iW / 2 - 0.15, -iW / 2 + 0.15):
                outlets.append(Outlet("nozzle", x0, x1, y, z - 0.25, feeder((x0 + x1) / 2)))
    returns = tuple(ReturnGrille(u.x, 0.0, b.int_height, dp.return_area, u.name) for u in units)

    return CoachGeometry(
        type_id=p.type_id, name=p.name, category=p.category,
        ext_length=L, ext_width=W, ext_height=H,
        int_length=round(iL, 4), int_width=round(iW, 4), int_height=b.int_height,
        doors=doors, windows=tuple(windows), seats=tuple(seats),
        standing_area=round(standing, 2), standing_density=p.passengers.standing_density,
        units=units, duct_type=dp.type, outlets=tuple(outlets), returns=returns,
        vestibule_length=p.vestibule_length, basis=dict(p.basis),
    )


def available_types() -> list[str]:
    return sorted(q.stem for q in TYPES_DIR.glob("*.yaml") if not q.stem.startswith("_"))


def load_type(type_id: str | Path) -> CoachTypeParams:
    path = Path(type_id)
    if not path.suffix:
        path = TYPES_DIR / f"{type_id}.yaml"
    return CoachTypeParams.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def with_changes(p: CoachTypeParams, **changes: dict) -> CoachTypeParams:
    """A copy of ``p`` with nested sections updated, e.g. doors={'per_side': 3}."""
    data = p.model_dump()
    for section, values in changes.items():
        if isinstance(values, dict):
            data[section] = {**data[section], **values}
        else:
            data[section] = values
    return CoachTypeParams.model_validate(data)
