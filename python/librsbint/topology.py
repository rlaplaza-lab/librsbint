"""Critical point data structures and Poincare-Hopf report helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._common import BOHR_TO_ANGSTROM


@dataclass(frozen=True)
class CriticalPointInfo:
    """Single critical point (attractor, BCP, RCP, or CCP) of a 3D scalar field."""

    cp_type: str  # "attractor" (3,-3), "bond" (3,-1), "ring" (3,+1), "cage" (3,+3)
    signature: str  # "(3,-3)", "(3,-1)", "(3,+1)", "(3,+3)"
    coords_bohr: np.ndarray
    field_value: float
    hessian_eigenvalues: np.ndarray
    bond_attractors: tuple[int, int] | None = None

    @property
    def coords_angstrom(self) -> np.ndarray:
        return self.coords_bohr * BOHR_TO_ANGSTROM

    @property
    def laplacian(self) -> float:
        return float(np.sum(self.hessian_eigenvalues))

    @property
    def ellipticity(self) -> float | None:
        if self.cp_type != "bond":
            return None
        l1, l2 = float(self.hessian_eigenvalues[0]), float(self.hessian_eigenvalues[1])
        return None if abs(l2) <= 1e-15 else abs(l1 / l2) - 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cp_type": self.cp_type,
            "signature": self.signature,
            "coords_bohr": [float(x) for x in self.coords_bohr],
            "field_value": float(self.field_value),
            "hessian_eigenvalues": [float(x) for x in self.hessian_eigenvalues],
            "laplacian": self.laplacian,
            "ellipticity": self.ellipticity,
            "bond_attractors": None if self.bond_attractors is None else list(self.bond_attractors),
        }


@dataclass(frozen=True)
class CriticalPointReport:
    """Complete critical-point network with Poincare-Hopf topological audit."""

    critical_points: list[CriticalPointInfo]
    n_attractors: int
    n_bonds: int
    n_rings: int
    n_cages: int
    poincare_hopf_residual: int

    @property
    def poincare_hopf_satisfied(self) -> bool:
        return self.poincare_hopf_residual == 0

    def by_type(self, cp_type: str) -> list[CriticalPointInfo]:
        return [cp for cp in self.critical_points if cp.cp_type == cp_type]

    def summary(self) -> str:
        status = (
            "OK" if self.poincare_hopf_satisfied else f"residual={self.poincare_hopf_residual:+d}"
        )
        return (
            f"CPs: {self.n_attractors} (3,-3), {self.n_bonds} (3,-1), "
            f"{self.n_rings} (3,+1), {self.n_cages} (3,+3) [Poincare-Hopf: {status}]"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_attractors": self.n_attractors,
            "n_bonds": self.n_bonds,
            "n_rings": self.n_rings,
            "n_cages": self.n_cages,
            "poincare_hopf_residual": self.poincare_hopf_residual,
            "poincare_hopf_satisfied": self.poincare_hopf_satisfied,
            "critical_points": [cp.to_dict() for cp in self.critical_points],
        }


_CP_TYPE_LABELS: dict[int, tuple[str, str]] = {
    -3: ("attractor", "(3,-3)"),
    -1: ("bond", "(3,-1)"),
    1: ("ring", "(3,+1)"),
    3: ("cage", "(3,+3)"),
}
