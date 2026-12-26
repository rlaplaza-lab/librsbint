"""High-level Wavefunction container and unified loaders across QC formats and objects.

Supports:
  - Canonical ``librsbint`` HDF5 v0.1 (``.h5``, ``.hdf5``)
  - AIMPAC ``.wfn`` and AIMAll ``.wfx`` wavefunction files
  - Gaussian ``.fchk`` / ``.fch`` formatted checkpoint files
  - Molden ``.molden`` / ``.molden.input`` / ``.mld`` files (PySCF, ORCA, Psi4, Molpro, standard)
  - Live PySCF mean-field, CASSCF/MP2, or raw AO density matrices directly
  - Live Psi4 ``Wavefunction`` or raw AO density matrices directly
  - Raw NumPy AO density matrices + basis specification directly
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import numpy as np

from .adapters._overlap import (
    audit_wavefunction_data,
    compute_ao_overlap,
    recover_natural_orbitals,
)
from .adapters.fchk import read_fchk
from .adapters.molden import read_molden
from .adapters.psi4 import extract_psi4_data
from .adapters.wfn import read_wfn, read_wfx
from .io import extract_pyscf_data, read_state_hdf5, write_state_hdf5
from .model import ElectronicState, GaussianBasis, System


def _compute_vnn(charges: np.ndarray, coords: np.ndarray) -> float:
    natom = int(charges.size)
    vnn = 0.0
    for i in range(natom):
        for j in range(i + 1, natom):
            r = float(np.linalg.norm(coords[i] - coords[j]))
            if r > 0.0:
                vnn += float(charges[i] * charges[j]) / r
    return vnn


class Wavefunction:
    """Context manager bundling live ``System``, ``GaussianBasis``, and ``ElectronicState`` handles.

    Also preserves optional correlated ``dm1_mo`` / ``dm2_mo`` pair-density arrays and format
    metadata, and supports one-line export to canonical HDF5 via :meth:`to_hdf5`.
    """

    def __init__(
        self,
        data: dict[str, Any],
        *,
        tol_norm: float = 1e-5,
    ) -> None:
        self._data = data
        s = data["system"]
        b = data["basis"]
        e = data["electronic"]

        norm_mode = 0 if b.get("normalization_convention", "pyscf_radial") == "pyscf_radial" else 1
        self.system = System(
            atomic_numbers=s["atomic_numbers"],
            coords_bohr=s["coords_bohr"],
            nuclear_charges=s["nuclear_charges"],
            net_charge=float(s["net_charge"]),
            spin_mult=int(s["spin_mult"]),
        )
        try:
            self.basis = GaussianBasis(
                coords_bohr=s["coords_bohr"],
                shell_centers=b["shell_centers"],
                shell_ang_mom=b["shell_ang_mom"],
                shell_is_spherical=b["shell_is_spherical"],
                shell_prim_offsets=b["shell_prim_offsets"],
                prim_exponents=b["prim_exponents"],
                prim_coeffs=b["prim_coeffs"],
                norm_mode=norm_mode,
            )
            self.state = ElectronicState(
                overlap=e["overlap"],
                dm_alpha=e["dm_alpha"],
                dm_beta=e["dm_beta"],
                n_alpha=float(e["n_alpha"]),
                n_beta=float(e["n_beta"]),
                is_restricted=bool(e.get("is_restricted", False)),
                is_complex=bool(e.get("is_complex", False)),
                tol_norm=tol_norm,
                mo_coeff_alpha=e.get("mo_coeff_alpha"),
                mo_occ_alpha=e.get("mo_occ_alpha"),
                mo_coeff_beta=e.get("mo_coeff_beta"),
                mo_occ_beta=e.get("mo_occ_beta"),
            )
        except Exception:
            self.close()
            raise

        pd = data.get("pairdensity") or {}
        self.dm1_mo: np.ndarray | None = pd.get("dm1_mo")
        self.dm2_mo: np.ndarray | None = pd.get("dm2_mo")
        self.metadata: dict[str, Any] = dict(data.get("metadata") or {})
        self.metadata.setdefault("method", str(s.get("method", "unknown")))
        self.metadata.setdefault(
            "reference_e_total", float(s.get("reference_e_total", float("nan")))
        )

    def partition(self, field: str = "aim", **kwargs: Any) -> Any:
        """Build a real-space :class:`Partition` for this wavefunction from any scalar field.

        Supports ``"aim"`` (``"qtaim"``/``"rho"``), ``"elf"``, ``"aim+elf"``, ``"rho_alpha"``,
        ``"rho_beta"``, ``"tau"``, and ``"neg_lap_rho"`` (VSCC).
        """
        from .basins import Partition

        return Partition.from_field(self, field, **kwargs)

    def describe_partition(self, partition: Any, **kwargs: Any) -> Any:
        """Inspect discovered basins in ``partition`` (IDs, labels, coords, optional 1e stats)."""
        return partition.describe(self, **kwargs)

    def grid(self, partition: Any, **kwargs: Any) -> Any:
        """Build an adaptive octree :class:`Grid` for ``partition``."""
        from .integrate import Grid

        return Grid.build(self, partition, **kwargs)

    def run_iqa(self, partition: Any, **kwargs: Any) -> Any:
        """Run IQA decomposition on ``partition`` (AIM, ELF, AIM+ELF, or any scalar field)."""
        from .iqa import run_iqa

        return run_iqa(self, partition, **kwargs)

    def integrate_basins(self, partition: Any, **kwargs: Any) -> Any:
        """Integrate 1e observables, delocalization indices, and covariances on ``partition``."""
        from .integrate import integrate_basins

        return integrate_basins(self, partition, **kwargs)

    def integrate_elf(self, **kwargs: Any) -> Any:
        """Run ELF basin integration with synaptic labels and optional QTAIM ∩ ELF polarity."""
        from .elf import integrate_elf

        return integrate_elf(self, **kwargs)

    def to_hdf5(self, path: str | Path) -> Path:
        """Write this wavefunction to a canonical ``librsbint`` HDF5 v0.1 file."""
        s = self._data["system"]
        return write_state_hdf5(
            path,
            atomic_numbers=s["atomic_numbers"],
            nuclear_charges=s["nuclear_charges"],
            coords_bohr=s["coords_bohr"],
            net_charge=float(s["net_charge"]),
            spin_mult=int(s["spin_mult"]),
            nuclear_repulsion=float(s["nuclear_repulsion"]),
            method=str(s.get("method", "unknown")),
            reference_e_total=float(s.get("reference_e_total", float("nan"))),
            reference_e_xc=float(s.get("reference_e_xc", float("nan"))),
            basis=self._data["basis"],
            electronic=self._data["electronic"],
            pairdensity=self._data.get("pairdensity"),
        )

    def close(self) -> None:
        for attr in ("state", "basis", "system"):
            obj = getattr(self, attr, None)
            if obj is not None:
                with contextlib.suppress(Exception):
                    obj.close()

    def __enter__(self) -> Wavefunction:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def from_hdf5(path: str | Path, *, tol_norm: float = 1e-6) -> Wavefunction:
    """Load a canonical ``librsbint`` HDF5 v0.1 file as a :class:`Wavefunction`."""
    data = read_state_hdf5(path)
    data.setdefault("metadata", {})["source_format"] = "hdf5"
    return Wavefunction(data, tol_norm=tol_norm)


def from_wfn(
    path: str | Path,
    *,
    n_alpha: int | None = None,
    spin_types: list[str] | None = None,
    tol_norm: float = 1e-4,
) -> Wavefunction:
    """Load an AIMPAC ``.wfn`` file as a validated :class:`Wavefunction`."""
    data = read_wfn(path, n_alpha=n_alpha, spin_types=spin_types, tol_audit=tol_norm)
    return Wavefunction(data, tol_norm=tol_norm)


def from_wfx(
    path: str | Path,
    *,
    ignore_edf: bool = False,
    tol_norm: float = 1e-4,
) -> Wavefunction:
    """Load an AIMAll ``.wfx`` extended wavefunction file as a validated :class:`Wavefunction`."""
    data = read_wfx(path, ignore_edf=ignore_edf, tol_audit=tol_norm)
    return Wavefunction(data, tol_norm=tol_norm)


def from_fchk(
    path: str | Path,
    *,
    density: str = "auto",
    derive_natural_orbitals: bool = True,
    allow_non_idempotent_mos: bool = False,
    tol_norm: float = 1e-4,
) -> Wavefunction:
    """Load a Gaussian ``.fchk`` file as a validated :class:`Wavefunction`."""
    data = read_fchk(
        path,
        density=density,
        derive_natural_orbitals=derive_natural_orbitals,
        allow_non_idempotent_mos=allow_non_idempotent_mos,
        tol_audit=tol_norm,
    )
    return Wavefunction(data, tol_norm=tol_norm)


def from_molden(
    path: str | Path,
    *,
    dialect: str = "auto",
    tol_norm: float = 1e-4,
) -> Wavefunction:
    """Load a Molden file (``.molden`` / ``.molden.input``) as a validated :class:`Wavefunction`."""
    data = read_molden(path, dialect=dialect, tol_audit=tol_norm)
    return Wavefunction(data, tol_norm=tol_norm)


def from_pyscf(
    mol: Any,
    mf_or_dm: Any | None = None,
    *,
    dm: Any | None = None,
    dm_alpha: np.ndarray | None = None,
    dm_beta: np.ndarray | None = None,
    derive_natural_orbitals: bool = True,
    allow_non_idempotent_mos: bool = False,
    tol_norm: float = 1e-6,
) -> Wavefunction:
    """Construct a :class:`Wavefunction` in memory from PySCF objects or AO density matrices.

    Supports PySCF mean-field (``RHF``/``UHF``/``ROHF``/``RKS``/``UKS``/``ROKS``), correlated
    (``CASSCF``/``CASCI``/``MP2``), and raw AO density matrices ``dm`` (total ``(nao, nao)`` or
    spin-resolved ``(2, nao, nao)`` / ``(dm_alpha, dm_beta)``).
    """
    data = extract_pyscf_data(
        mol,
        mf_or_dm,
        dm=dm,
        dm_alpha=dm_alpha,
        dm_beta=dm_beta,
        derive_natural_orbitals=derive_natural_orbitals,
        allow_non_idempotent_mos=allow_non_idempotent_mos,
    )
    return Wavefunction(data, tol_norm=tol_norm)


def from_psi4(
    wfn: Any,
    *,
    dm: Any | None = None,
    dm_alpha: Any | None = None,
    dm_beta: Any | None = None,
    derive_natural_orbitals: bool = True,
    allow_non_idempotent_mos: bool = False,
    tol_norm: float = 1e-4,
) -> Wavefunction:
    """Construct a :class:`Wavefunction` directly in memory from a ``psi4.core.Wavefunction``
    (or user-supplied Psi4/NumPy AO density matrices in Psi4's CCA basis ordering).
    """
    data = extract_psi4_data(
        wfn,
        dm=dm,
        dm_alpha=dm_alpha,
        dm_beta=dm_beta,
        derive_natural_orbitals=derive_natural_orbitals,
        allow_non_idempotent_mos=allow_non_idempotent_mos,
        tol_audit=tol_norm,
    )
    return Wavefunction(data, tol_norm=tol_norm)


def from_density_matrix(
    atomic_numbers: np.ndarray,
    coords_bohr: np.ndarray,
    basis: dict[str, Any],
    dm: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    *,
    dm_alpha: np.ndarray | None = None,
    dm_beta: np.ndarray | None = None,
    nuclear_charges: np.ndarray | None = None,
    overlap: np.ndarray | None = None,
    derive_natural_orbitals: bool = True,
    allow_non_idempotent_mos: bool = False,
    tol_norm: float = 1e-5,
) -> Wavefunction:
    """Construct a :class:`Wavefunction` directly from raw NumPy geometry, basis dict, and AO DM.

    If ``overlap`` is omitted, the exact analytic Gaussian AO overlap matrix ``S`` is computed
    automatically. For idempotent density matrices, occupied natural orbitals are recovered via
    Lowdin diagonalization so HF/DFT-IQA exchange works directly from a density matrix.
    """
    z_int = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
    z_chg = (
        np.ascontiguousarray(z_int, dtype=np.float64)
        if nuclear_charges is None
        else np.ascontiguousarray(nuclear_charges, dtype=np.float64)
    )
    coords = np.ascontiguousarray(coords_bohr, dtype=np.float64)
    ovlp = (
        compute_ao_overlap(coords, basis)
        if overlap is None
        else np.ascontiguousarray(overlap, dtype=np.float64)
    )

    if dm_alpha is not None and dm_beta is not None:
        da = np.ascontiguousarray(dm_alpha, dtype=np.float64)
        db = np.ascontiguousarray(dm_beta, dtype=np.float64)
        is_restricted = False
    elif dm is not None:
        if isinstance(dm, tuple):
            da = np.ascontiguousarray(dm[0], dtype=np.float64)
            db = np.ascontiguousarray(dm[1], dtype=np.float64)
            is_restricted = False
        else:
            dm_arr = np.ascontiguousarray(dm, dtype=np.float64)
            if dm_arr.ndim == 3 and dm_arr.shape[0] == 2:
                da, db = dm_arr[0].copy(), dm_arr[1].copy()
                is_restricted = False
            elif dm_arr.ndim == 2:
                da = np.ascontiguousarray(0.5 * dm_arr, dtype=np.float64)
                db = da.copy()
                is_restricted = True
            else:
                raise ValueError(f"Unsupported density matrix shape: {dm_arr.shape}")
    else:
        raise ValueError("Provide dm or both dm_alpha and dm_beta")

    n_alpha = float(np.einsum("ij,ij->", da, ovlp))
    n_beta = float(np.einsum("ij,ij->", db, ovlp))

    mo_ca: np.ndarray | None = None
    mo_cb: np.ndarray | None = None
    mo_oa: np.ndarray | None = None
    mo_ob: np.ndarray | None = None
    is_idemp = False

    if derive_natural_orbitals:
        ca_no, oa_no, idemp_a, _ = recover_natural_orbitals(ovlp, da)
        if is_restricted:
            cb_no, ob_no, idemp_b = ca_no.copy(), oa_no.copy(), idemp_a
        else:
            cb_no, ob_no, idemp_b, _ = recover_natural_orbitals(ovlp, db)
        is_idemp = bool(idemp_a and idemp_b)
        if is_idemp or allow_non_idempotent_mos:
            mo_ca, mo_oa = ca_no, oa_no
            mo_cb, mo_ob = cb_no, ob_no

    data: dict[str, Any] = {
        "system": {
            "atomic_numbers": z_int,
            "nuclear_charges": z_chg,
            "coords_bohr": coords,
            "net_charge": float(np.sum(z_chg)) - (n_alpha + n_beta),
            "spin_mult": round(abs(n_alpha - n_beta)) + 1,
            "nuclear_repulsion": _compute_vnn(z_chg, coords),
            "method": "density_matrix",
            "reference_e_total": float("nan"),
            "reference_e_xc": float("nan"),
        },
        "basis": dict(basis),
        "electronic": {
            "overlap": ovlp,
            "dm_alpha": da,
            "dm_beta": db,
            "mo_coeff_alpha": mo_ca,
            "mo_coeff_beta": mo_cb,
            "mo_occ_alpha": mo_oa,
            "mo_occ_beta": mo_ob,
            "n_alpha": n_alpha,
            "n_beta": n_beta,
            "is_restricted": is_restricted,
            "is_complex": False,
            "method": "density_matrix",
            "functional_id": "",
        },
        "metadata": {
            "source_format": "density_matrix",
            "is_idempotent": is_idemp,
        },
    }
    audit_wavefunction_data(data, tol_tr=tol_norm, tol_ortho=tol_norm)
    return Wavefunction(data, tol_norm=tol_norm)


def load(source: Any, *args: Any, **kwargs: Any) -> Wavefunction:
    """Auto-detect and load a :class:`Wavefunction` from file path or in-memory QC objects.

    Supported file extensions:
      - ``.h5``, ``.hdf5`` -> :func:`from_hdf5`
      - ``.wfn`` -> :func:`from_wfn`
      - ``.wfx`` -> :func:`from_wfx`
      - ``.fchk``, ``.fch`` -> :func:`from_fchk`
      - ``.molden``, ``.molden.input``, ``.mld`` -> :func:`from_molden`

    Supported in-memory objects:
      - ``load(mol, mf_or_dm, ...)`` -> :func:`from_pyscf` (PySCF ``gto.Mole`` + MF/CASSCF/MP2/DM)
      - ``load(psi4_wfn, ...)`` -> :func:`from_psi4` (duck-typed ``psi4.core.Wavefunction``)
    """
    if isinstance(source, (str, Path)):
        p = Path(source)
        name_low = p.name.lower()
        suf = p.suffix.lower()
        if suf in (".h5", ".hdf5"):
            return from_hdf5(p, **kwargs)
        if suf == ".wfn":
            return from_wfn(p, **kwargs)
        if suf == ".wfx":
            return from_wfx(p, **kwargs)
        if suf in (".fchk", ".fch"):
            return from_fchk(p, **kwargs)
        if suf in (".molden", ".mld") or name_low.endswith(".molden.input"):
            return from_molden(p, **kwargs)
        raise ValueError(
            f"Unsupported wavefunction file extension for {p.name!r}; "
            "supported: .h5, .hdf5, .wfn, .wfx, .fchk, .fch, .molden, .molden.input, .mld"
        )

    # PySCF gto.Mole object (has intor & bas_angular)
    if hasattr(source, "intor") and hasattr(source, "bas_angular"):
        mf_or_dm = args[0] if args else None
        return from_pyscf(source, mf_or_dm, **kwargs)

    # Psi4 Wavefunction object (has molecule, basisset, Da)
    if hasattr(source, "molecule") and hasattr(source, "basisset") and hasattr(source, "Da"):
        return from_psi4(source, **kwargs)

    raise TypeError(
        f"Cannot auto-load Wavefunction from object of type {type(source).__name__!r}; "
        "pass a supported file path, PySCF (mol, mf_or_dm), Psi4 Wavefunction, "
        "or call from_density_matrix(...)."
    )
