"""Suction force one apple needs, from its estimated weight and the picking sequence.

Default sequence (detach="support_twist_pull"), the team's method and Tevel's EP 3 881 669 Figs. 7A-7B:
the cup comes from below, on the side opposite the stem, and supports the apple; it rotates the apple
about the stem axis as far as it can; then it pulls the apple off along the stem axis.

- support: the weight presses the apple into the cup, so holding it needs no suction.
- twist: the cup turns the apple only by friction at its lip. Vacuum force F presses the lip on the skin,
  so the torque it can pass is mu * F * R (R = lip radius). Needed: F >= S * T_stem / (mu * R).
  This does not depend on the apple's weight, only on the stem and the cup. (Weight pressing into the
  cup would add a little friction; it is left out to stay conservative.)
- pull: the cup pulls downward along the stem; the weight helps. Needed: F >= S * max(0, F_stem - m g).
  Rotation should weaken the stem, but no measured residual pull force was found, so the pull-only
  value is used (conservative).
- transfer: after detachment the cup may tilt sideways to put the apple down (Figs. 9B-9C), so the
  Schmalz case for a vertical cup with a vertical load is checked: F >= S * m (g + a) / mu.

Side sequence (detach="side_twist_pull"), Tevel EP 3 881 669 Figs. 5A-6 and its flying harvester: the cup comes
horizontally from the camera side, holds the apple on its side face, the arm rotates about its own axis, then
pulls the apple off horizontally.
- twist: same lip-friction torque as above, F >= S * T_stem / (mu * R) (the measured twist torque is used for
  the rotation; rotating about the arm axis also bends the stem, which needs less force, so this is conservative).
- pull: horizontal, so the weight does not help and must be held by friction: F >= S * (F_stem + m g / mu).
  Horizontal pulls in the field: 33.2 +- 7.5 N (obtuse stem-branch angle) and 13.0 +- 7.0 N (acute)
  (Li et al. 2020, Scientia Horticulturae, "Experimental and simulation analysis of optimum picking patterns
  for robotic apple harvesting"); the 95 % value 28.3 N of Lu et al. (2022) is kept for consistency.
- transfer: as above.

Other sequences: "side_pull" (cup on the side of the apple, pulled straight off: F >= S (F_stem + m g / mu))
and "none" (another tool separates the apple; transfer only).

Required force = the largest phase. Required vacuum = F / cup area (theoretical, flat seal).
Capacity = supply vacuum * cup area, also theoretical; a real cup on a curved, waxy apple holds less.

Sources:
- Lu, Dickinson, Lammers, Zhang, Chu, Li (2022) "Design and Evaluation of End Effectors for a Vacuum-Based
  Robotic Apple Harvester", Journal of the ASABE 65(5): 963-974, doi:10.13031/ja.14970. Three apple
  varieties: pulling force 28.3 N and twisting torque 0.257 N m detach 95 % of apples. Their best (straight
  silicone) cup: 87 % overall, 65 % by rotation alone.
- Schmalz, "Theoretical holding force of a suction cup": load cases, mu 0.5 for dry surfaces (0.2-0.3 wet),
  safety factor at least 1.5 (2.0 or more for critical surfaces).
- Biosystems Engineering 2024, "Vacuum suction end-effector development for robotic harvesters of fresh
  market apples": 33 mm cup and -65 kPa recommended, rotate-and-pull better than pull alone.
- Tevel Aerobotics, EP 3 881 669 B1: approach opposite the stem, vacuum, rotation about the stem axis; the
  nipple "withstand[s] rotation forces (moment) of up to 1 kgf-meter" in certain embodiments. No cup size,
  vacuum or force values are disclosed.
- Cup 30 mm: the footprint the suction-point models were trained with (suction.CUP_MM).
  Arm acceleration 5 m/s^2 is an assumption for this project.
"""
from dataclasses import asdict, dataclass
import math

G = 9.80665
SEQUENCES = ("support_twist_pull", "side_twist_pull", "side_pull", "none")


@dataclass(frozen=True)
class Assumptions:
    cup_mm: float = 30.0
    supply_kpa: float = 65.0
    friction: float = 0.5
    safety: float = 1.5
    accel_ms2: float = 5.0
    detach_n: float = 28.3
    twist_nm: float = 0.257
    detach: str = "support_twist_pull"

    def __post_init__(self):
        if self.detach not in SEQUENCES:
            raise ValueError(f"detach must be one of {SEQUENCES}")
        for name in ("cup_mm", "supply_kpa", "friction", "safety"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if min(self.accel_ms2, self.detach_n, self.twist_nm) < 0:
            raise ValueError("Acceleration, detachment force and torque cannot be negative")

    @property
    def radius_m(self):
        return self.cup_mm / 2000

    @property
    def area_m2(self):
        return math.pi * self.radius_m ** 2

    @property
    def capacity_n(self):
        return self.supply_kpa * 1000 * self.area_m2

    @property
    def torque_capacity_nm(self):
        """Torque the lip can pass at the supply vacuum, before the safety factor."""
        return self.friction * self.capacity_n * self.radius_m


DEFAULT = Assumptions()


def phases(weight_g, a=DEFAULT):
    m = weight_g / 1000
    out = dict(transfer=m * (G + a.accel_ms2) / a.friction * a.safety)
    if a.detach == "support_twist_pull":
        out["twist"] = a.safety * a.twist_nm / (a.friction * a.radius_m)
        out["pull"] = a.safety * max(0.0, a.detach_n - m * G)
    elif a.detach == "side_twist_pull":
        out["twist"] = a.safety * a.twist_nm / (a.friction * a.radius_m)
        out["pull"] = (a.detach_n + m * G / a.friction) * a.safety
    elif a.detach == "side_pull":
        out["pull"] = (a.detach_n + m * G / a.friction) * a.safety
    return out


def required(weight_g, a=DEFAULT):
    """Force breakdown for one apple, or None when its weight is unknown."""
    if weight_g is None or not math.isfinite(weight_g) or weight_g <= 0:
        return None
    by_phase = phases(weight_g, a)
    limiting = max(by_phase, key=by_phase.get)
    force = by_phase[limiting]
    return dict(required_force_n=force,
                required_vacuum_kpa=force / a.area_m2 / 1000,
                limiting_phase=limiting,
                **{f"{k}_phase_n": v for k, v in by_phase.items()},
                capacity_n=a.capacity_n,
                margin=a.capacity_n / force,
                within_supply=force <= a.capacity_n)


def weight_range_within_supply(a=DEFAULT, upto_g=2000):
    """Lightest and heaviest weight (1 g steps) the assumed cup and vacuum can take on paper."""
    ok = [g for g in range(1, upto_g + 1) if required(g, a)["within_supply"]]
    return (ok[0], ok[-1]) if ok else None


def smallest_cup_mm(a=DEFAULT, weight_g=200.0):
    """Smallest cup (0.5 mm steps, 15-60 mm) that passes for this weight at the supply vacuum."""
    for tenth in range(150, 601, 5):
        b = Assumptions(**{**asdict(a), "cup_mm": tenth / 10})
        if required(weight_g, b)["within_supply"]:
            return tenth / 10
    return None


def envelope(cups=(25, 30, 33, 35, 40, 50), vacuums=(40, 50, 65, 80), a=DEFAULT):
    """Grid of cup diameter x supply vacuum: margin for the twist and the heaviest apple that passes."""
    rows = []
    for d in cups:
        for p in vacuums:
            b = Assumptions(**{**asdict(a), "cup_mm": d, "supply_kpa": p})
            span = weight_range_within_supply(b)
            rows.append(dict(cup_mm=d, supply_kpa=p, capacity_n=b.capacity_n,
                             torque_capacity_nm=b.torque_capacity_nm,
                             weight_range_g=list(span) if span else None))
    return rows


def describe(a=DEFAULT):
    span = weight_range_within_supply(a)
    return dict(asdict(a), area_mm2=a.area_m2 * 1e6, capacity_n=a.capacity_n,
                torque_capacity_nm=a.torque_capacity_nm,
                weight_range_within_supply_g=list(span) if span else None,
                smallest_cup_mm_for_200g=smallest_cup_mm(a))


if __name__ == "__main__":
    import json
    print(json.dumps(describe(), indent=2))
    for grams in (50, 120, 200, 300, 700):
        print(grams, "g", json.dumps({k: round(v, 2) if isinstance(v, float) else v
                                      for k, v in required(grams).items()}))
    for seq in SEQUENCES:
        b = Assumptions(detach=seq)
        print(seq, "within supply (g):", weight_range_within_supply(b), "smallest cup for 200 g:", smallest_cup_mm(b))
