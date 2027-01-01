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
from typing import TYPE_CHECKING, Any

import numpy as np

from ._common import (
    assemble_wavefunction_data,
    compute_vnn,
    maybe_recover_natural_orbitals,
    resolve_norm_mode,
    unpack_spin_dm,
)
from .adapters._overlap import audit_wavefunction_data, compute_ao_overlap
from .adapters.fchk import read_fchk
from .adapters.molden import read_molden
from .adapters.psi4 import extract_psi4_data
from .adapters.wfn import read_wfn, read_wfx
from .io import extract_pyscf_data, read_state_hdf5, write_data_hdf5
from .model import ElectronicState, GaussianBasis, System

if TYPE_CHECKING:
    from .symmetry import SymmetryInfo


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
                norm_mode=resolve_norm_mode(b),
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
            with contextlib.suppress(Exception):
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
        """Build a real-space :class:`Partition` for this wavefunction from any scalar field."""
        from .basins import Partition

        return Partition.from_field(self, field, **kwargs)

    def symmetry(
        self,
        *,
        tol_bohr: float = 2e-3,
        tol_density: float = 1e-5,
        verify_electronic: bool = True,
        subgroup: str | None = None,
    ) -> SymmetryInfo:
        """Analyze molecular and (optionally) electronic symmetry via ``libmolsymm``."""
        from .symmetry import analyze_symmetry, verify_electronic_symmetry

        info = analyze_symmetry(self.system, tol_bohr=tol_bohr, subgroup=subgroup)
        if not verify_electronic:
            return info
        el_info, _, _ = verify_electronic_symmetry(
            self,
            sym=info,
            tol_bohr=tol_bohr,
            tol_density=tol_density,
        )
        return el_info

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
        return write_data_hdf5(path, self._data)

    def close(self) -> None:
        first_err: Exception | None = None
        for attr in ("state", "basis", "system"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception as exc:
                    if first_err is None:
                        first_err = exc
        if first_err is not None:
            raise first_err

    def __enter__(self) -> Wavefunction:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def from_hdf5(path: str | Path, *, tol_norm: float = 1e-6) -> Any:
    """Load a canonical ``librsbint`` HDF5 v0.1 (molecular) or v0.2 (periodic) file."""
    data = read_state_hdf5(path)
    data.setdefault("metadata", {})["source_format"] = "hdf5"
    if "lattice_bohr" in data["system"] or "grid" in data:
        from .pbc import PeriodicWavefunction

        return PeriodicWavefunction(data, tol_norm=tol_norm)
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
    """Construct a :class:`Wavefunction` in memory from PySCF objects or AO density matrices."""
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
    """Construct a :class:`Wavefunction` in memory from a ``psi4.core.Wavefunction``."""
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
    """Construct a :class:`Wavefunction` directly from raw NumPy geometry, basis dict, and AO DM."""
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
    da, db, is_restricted = unpack_spin_dm(dm, dm_alpha, dm_beta)
    n_alpha = float(np.einsum("ij,ij->", da, ovlp))
    n_beta = float(np.einsum("ij,ij->", db, ovlp))
    mo_ca, mo_cb, mo_oa, mo_ob, is_idemp = maybe_recover_natural_orbitals(
        ovlp,
        da,
        db,
        is_restricted=is_restricted,
        derive=derive_natural_orbitals,
        allow_non_idempotent=allow_non_idempotent_mos,
    )

    data = assemble_wavefunction_data(
        atomic_numbers=z_int,
        nuclear_charges=z_chg,
        coords_bohr=coords,
        net_charge=float(np.sum(z_chg)) - (n_alpha + n_beta),
        spin_mult=round(abs(n_alpha - n_beta)) + 1,
        nuclear_repulsion=compute_vnn(z_chg, coords),
        basis=dict(basis),
        overlap=ovlp,
        dm_alpha=da,
        dm_beta=db,
        mo_coeff_alpha=mo_ca,
        mo_coeff_beta=mo_cb,
        mo_occ_alpha=mo_oa,
        mo_occ_beta=mo_ob,
        n_alpha=n_alpha,
        n_beta=n_beta,
        is_restricted=is_restricted,
        method="density_matrix",
        source_format="density_matrix",
        metadata={"is_idempotent": is_idemp},
    )
    audit_wavefunction_data(data, tol_tr=tol_norm, tol_ortho=tol_norm)
    return Wavefunction(data, tol_norm=tol_norm)


def load(source: Any, *args: Any, **kwargs: Any) -> Any:
    """Auto-detect and load a :class:`Wavefunction` or :class:`PeriodicWavefunction`."""
    if isinstance(source, (str, Path)):
        if args:
            raise TypeError(f"load(path) takes no extra positional arguments, got {len(args)}")
        p = Path(source)
        name_low = p.name.lower()
        name_up = p.name.upper()
        suf = p.suffix.lower()
        if p.is_dir() and ((p / "data-file-schema.xml").exists() or name_low.endswith(".save")):
            from .pbc import from_qe

            return from_qe(p, **kwargs)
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
        if suf in (".cube", ".cub"):
            from .pbc import from_cube

            return from_cube(p, **kwargs)
        if suf == ".xsf":
            from .pbc import from_xsf

            return from_xsf(p, **kwargs)
        if (
            name_up.startswith(("CHGCAR", "AECCAR", "ELFCAR", "LOCPOT", "PARCHG", "WAVECAR"))
            or name_up == "CHG"
        ):
            from .pbc import from_vasp

            return from_vasp(p, **kwargs)
        raise ValueError(
            f"Unsupported wavefunction file extension for {p.name!r}; "
            "supported: .h5, .hdf5, .wfn, .wfx, .fchk, .fch, .molden, .molden.input, .mld, "
            ".cube, .xsf, VASP CHGCAR/AECCAR*/ELFCAR/WAVECAR, QE *.save"
        )

    if hasattr(source, "lattice_vectors") and hasattr(source, "pbc_intor"):
        if len(args) != 1:
            raise TypeError("load(cell, mf) requires a PySCF-PBC Cell and mean-field object")
        from .pbc import from_pyscf_pbc

        return from_pyscf_pbc(source, args[0], **kwargs)

    if hasattr(source, "intor") and hasattr(source, "bas_angular"):
        if len(args) > 1:
            raise TypeError(
                f"load(mol, mf_or_dm) takes at most 2 positional args, got {len(args) + 1}"
            )
        mf_or_dm = args[0] if args else None
        return from_pyscf(source, mf_or_dm, **kwargs)

    if hasattr(source, "molecule") and hasattr(source, "basisset") and hasattr(source, "Da"):
        if args:
            raise TypeError(f"load(psi4_wfn) takes no extra positional arguments, got {len(args)}")
        return from_psi4(source, **kwargs)

    raise TypeError(
        f"Cannot auto-load Wavefunction from object of type {type(source).__name__!r}; "
        "pass a supported file path, PySCF (mol, mf_or_dm), Psi4 Wavefunction, "
        "or call from_density_matrix(...)."
    )
