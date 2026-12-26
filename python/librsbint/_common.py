"""Shared internal constants, chemistry tables, HDF5 helpers, and wavefunction utilities."""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import importlib.metadata
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ._ffi import build_summary, version

SCHEMA_NAME = "librsbint"
SCHEMA_VERSION = "0.1"

BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
NUCLEUS_MATCH_TOL_BOHR = 0.45
OCC_TOL = 1e-8
POP_FLOOR = 1e-12
REFINEMENT_SHIFT = 31
REFINEMENT_MASK = 0x7FFFFFFF

# Full IUPAC periodic table Z = 0..118 ("X" for dummy/ghost atom Z=0).
ELEMENT_SYMBOLS: tuple[str, ...] = (
    "X",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
)
SYMBOL_TO_Z: dict[str, int] = {sym.upper(): z for z, sym in enumerate(ELEMENT_SYMBOLS) if z > 0}


def element_symbol(z: int) -> str:
    """Return the IUPAC element symbol for atomic number ``z`` (fallback ``Z{z}``)."""
    iz = int(z)
    if 0 < iz < len(ELEMENT_SYMBOLS):
        return ELEMENT_SYMBOLS[iz]
    return f"Z{iz}"


def decode_refinement_ids(basin_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode common-refinement composite IDs ``(b1 << 31) | b2`` into ``(b1, b2)``."""
    arr = np.asarray(basin_ids, dtype=np.int64)
    return arr >> REFINEMENT_SHIFT, arr & REFINEMENT_MASK


def resolve_norm_mode(basis: Mapping[str, Any]) -> int:
    """Map ``normalization_convention`` to Fortran ``norm_mode`` (0=pyscf_radial, 1=raw_unit)."""
    raw = basis.get("normalization_convention", "pyscf_radial")
    conv = raw.decode("utf-8") if isinstance(raw, (bytes, np.bytes_)) else str(raw)
    if conv in ("pyscf_radial", "pyscf_gto"):
        return 0
    if conv == "raw_unit":
        return 1
    raise ValueError(
        f"Unknown normalization_convention {conv!r}; expected 'pyscf_radial' or 'raw_unit'"
    )


def parse_fortran_float(token: str) -> float:
    """Parse a float string supporting Fortran ``D``/``d`` exponent notation."""
    return float(token.replace("D", "E").replace("d", "e"))


def compute_vnn(charges: np.ndarray, coords: np.ndarray) -> float:
    """Compute classical nuclear repulsion energy sum_{A<B} Z_A Z_B / |R_A - R_B| (Hartree)."""
    q = np.asarray(charges, dtype=np.float64)
    r = np.asarray(coords, dtype=np.float64)
    n = int(q.size)
    if n < 2:
        return 0.0
    i, j = np.triu_indices(n, k=1)
    dists = np.linalg.norm(r[i] - r[j], axis=1)
    pos = dists > 0.0
    return float(np.sum((q[i[pos]] * q[j[pos]]) / dists[pos]))


def dm_from_mo(mo_coeff: np.ndarray, mo_occ: np.ndarray) -> np.ndarray:
    """Build single-spin AO density matrix ``D = C diag(occ) C^T``."""
    c = np.ascontiguousarray(mo_coeff, dtype=np.float64)
    o = np.ascontiguousarray(mo_occ, dtype=np.float64)
    if c.shape[1] == 0:
        return np.zeros((c.shape[0], c.shape[0]), dtype=np.float64)
    return np.ascontiguousarray((c * o[None, :]) @ c.T, dtype=np.float64)


def unpack_spin_dm(
    dm: Any | None,
    dm_alpha: Any | None,
    dm_beta: Any | None,
    *,
    converter: Callable[[Any], np.ndarray] | None = None,
    default_restricted: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Unpack total or spin-resolved AO density matrices into ``(dm_a, dm_b, is_restricted)``."""
    conv = (
        converter
        if converter is not None
        else (lambda x: np.ascontiguousarray(x, dtype=np.float64))
    )
    if dm_alpha is not None and dm_beta is not None:
        return conv(dm_alpha), conv(dm_beta), False
    if dm_alpha is not None or dm_beta is not None:
        raise ValueError("Provide both dm_alpha and dm_beta, or a single dm")
    if dm is None:
        raise ValueError("Provide dm or both dm_alpha and dm_beta")
    if isinstance(dm, (tuple, list)):
        if len(dm) != 2:
            raise ValueError(f"Expected 2-tuple/list (dm_alpha, dm_beta), got length {len(dm)}")
        return conv(dm[0]), conv(dm[1]), False
    arr = conv(dm)
    if arr.ndim == 3 and arr.shape[0] == 2:
        return (
            np.ascontiguousarray(arr[0], dtype=np.float64),
            np.ascontiguousarray(arr[1], dtype=np.float64),
            False,
        )
    if arr.ndim == 2:
        da = np.ascontiguousarray(0.5 * arr, dtype=np.float64)
        return da, da.copy(), default_restricted
    raise ValueError(f"Unsupported density matrix shape: {arr.shape}")


def maybe_recover_natural_orbitals(
    ovlp: np.ndarray,
    dm_a: np.ndarray,
    dm_b: np.ndarray,
    *,
    is_restricted: bool,
    derive: bool,
    allow_non_idempotent: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, bool]:
    """Optionally recover Lowdin natural orbitals for both spins."""
    if not derive:
        return None, None, None, None, False
    from .adapters._overlap import recover_natural_orbitals

    ca_no, oa_no, idemp_a, _ = recover_natural_orbitals(ovlp, dm_a)
    if is_restricted:
        cb_no, ob_no, idemp_b = ca_no.copy(), oa_no.copy(), idemp_a
    else:
        cb_no, ob_no, idemp_b, _ = recover_natural_orbitals(ovlp, dm_b)
    is_idemp = bool(idemp_a and idemp_b)
    if is_idemp or allow_non_idempotent:
        return ca_no, cb_no, oa_no, ob_no, is_idemp
    return None, None, None, None, is_idemp


def build_basis_dict(
    *,
    shell_centers: Sequence[int] | np.ndarray,
    shell_ang_mom: Sequence[int] | np.ndarray,
    shell_is_spherical: Sequence[int] | np.ndarray,
    shell_prim_offsets: Sequence[int] | np.ndarray,
    prim_exponents: Sequence[float] | np.ndarray,
    prim_coeffs: Sequence[float] | np.ndarray,
    nao: int,
    normalization_convention: str = "raw_unit",
) -> dict[str, Any]:
    """Build a canonical segmented librsbint basis dictionary."""
    return {
        "shell_centers": np.ascontiguousarray(shell_centers, dtype=np.int32),
        "shell_ang_mom": np.ascontiguousarray(shell_ang_mom, dtype=np.int32),
        "shell_is_spherical": np.ascontiguousarray(shell_is_spherical, dtype=np.int8),
        "shell_prim_offsets": np.ascontiguousarray(shell_prim_offsets, dtype=np.int32),
        "prim_exponents": np.ascontiguousarray(prim_exponents, dtype=np.float64),
        "prim_coeffs": np.ascontiguousarray(prim_coeffs, dtype=np.float64),
        "ao_ordering": "pyscf_cart",
        "spherical_convention": "pyscf_sph",
        "normalization_convention": normalization_convention,
        "nao": int(nao),
    }


def assemble_wavefunction_data(
    *,
    atomic_numbers: np.ndarray,
    nuclear_charges: np.ndarray,
    coords_bohr: np.ndarray,
    net_charge: float,
    spin_mult: int,
    nuclear_repulsion: float,
    basis: dict[str, Any],
    overlap: np.ndarray,
    dm_alpha: np.ndarray,
    dm_beta: np.ndarray,
    n_alpha: float,
    n_beta: float,
    is_restricted: bool,
    method: str,
    source_format: str,
    mo_coeff_alpha: np.ndarray | None = None,
    mo_coeff_beta: np.ndarray | None = None,
    mo_occ_alpha: np.ndarray | None = None,
    mo_occ_beta: np.ndarray | None = None,
    reference_e_total: float = float("nan"),
    reference_e_xc: float = float("nan"),
    functional_id: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a canonical librsbint wavefunction dictionary."""
    meta = {"source_format": source_format}
    if metadata:
        meta.update(metadata)
    return {
        "system": {
            "atomic_numbers": np.ascontiguousarray(atomic_numbers, dtype=np.int32),
            "nuclear_charges": np.ascontiguousarray(nuclear_charges, dtype=np.float64),
            "coords_bohr": np.ascontiguousarray(coords_bohr, dtype=np.float64),
            "net_charge": float(net_charge),
            "spin_mult": int(spin_mult),
            "nuclear_repulsion": float(nuclear_repulsion),
            "method": method,
            "reference_e_total": float(reference_e_total),
            "reference_e_xc": float(reference_e_xc),
        },
        "basis": basis,
        "electronic": {
            "overlap": np.ascontiguousarray(overlap, dtype=np.float64),
            "dm_alpha": np.ascontiguousarray(dm_alpha, dtype=np.float64),
            "dm_beta": np.ascontiguousarray(dm_beta, dtype=np.float64),
            "mo_coeff_alpha": mo_coeff_alpha,
            "mo_coeff_beta": mo_coeff_beta,
            "mo_occ_alpha": mo_occ_alpha,
            "mo_occ_beta": mo_occ_beta,
            "n_alpha": float(n_alpha),
            "n_beta": float(n_beta),
            "is_restricted": bool(is_restricted),
            "is_complex": False,
            "method": method,
            "functional_id": functional_id,
        },
        "metadata": meta,
    }


def decode_hdf5_attr(val: Any) -> Any:
    """Decode HDF5 attribute scalar/bytes/JSON into native Python types."""
    if isinstance(val, (bytes, np.bytes_)):
        val = val.decode("utf-8")
    elif isinstance(val, np.bool_):
        return bool(val)
    elif isinstance(val, np.integer):
        return int(val)
    elif isinstance(val, np.floating):
        return float(val)
    if isinstance(val, str) and val and val[0] in ("{", "["):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def decode_hdf5_str_array(arr: Any) -> list[str]:
    """Decode an HDF5 string dataset (fixed ASCII or variable-length UTF-8) to ``list[str]``."""
    return [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]


def write_hdf5_strings(grp: h5py.Group, name: str, strings: Sequence[str]) -> h5py.Dataset:
    """Write a sequence of arbitrary Unicode strings safely using HDF5 UTF-8 string dtype."""
    return grp.create_dataset(
        name,
        data=list(strings),
        dtype=h5py.string_dtype(encoding="utf-8"),
    )


def sha256_arrays(*arrays: np.ndarray) -> str:
    """Deterministic SHA-256 hex digest over a sequence of NumPy arrays."""
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(a.dtype.str.encode("ascii"))
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


@contextlib.contextmanager
def atomic_hdf5_write(path: str | Path) -> Iterator[h5py.File]:
    """Open a temporary HDF5 file with standard schema attrs and atomically replace ``path``."""
    dest = Path(path)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs["schema_name"] = SCHEMA_NAME
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["units_length"] = "bohr"
            f.attrs["units_energy"] = "hartree"
            f.attrs["units_charge"] = "e"
            yield f
        tmp.replace(dest)
    except Exception:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def write_hdf5_provenance(
    f: h5py.File,
    *,
    extra: Mapping[str, Any] | None = None,
    hash_inputs: Sequence[np.ndarray] | None = None,
) -> None:
    """Write a standardized ``/provenance`` group into an open HDF5 file."""
    gprov = f.create_group("provenance")
    try:
        ver_str = ".".join(str(x) for x in version())
        summary = build_summary()
    except (FileNotFoundError, OSError):
        try:
            ver_str = importlib.metadata.version("librsbint")
        except importlib.metadata.PackageNotFoundError:
            ver_str = "0.1.0"
        summary = "python-only"
    gprov.attrs["library_version"] = ver_str
    gprov.attrs["build_summary"] = summary
    gprov.attrs["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    if hash_inputs is not None:
        gprov.attrs["sha256_inputs"] = sha256_arrays(*hash_inputs)
    if extra:
        for k, v in extra.items():
            gprov.attrs[str(k)] = json.dumps(v) if isinstance(v, (dict, list, tuple)) else v


def align_basin_overlaps(
    target_ids: np.ndarray, ovlp: Mapping[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align sorted ``basin_overlaps`` outputs to ``target_ids`` in vectorized O(nb log nb)."""
    nb = int(target_ids.size)
    loc_aligned = np.zeros(nb, dtype=np.float64)
    deloc_aligned = np.zeros((nb, nb), dtype=np.float64)
    vol_aligned = np.zeros(nb, dtype=np.float64)

    ov_ids = np.asarray(ovlp["basin_ids"], dtype=np.int64)
    if nb == 0 or ov_ids.size == 0:
        return loc_aligned, deloc_aligned, vol_aligned

    pos = np.searchsorted(ov_ids, target_ids)
    valid = (pos < ov_ids.size) & (ov_ids[np.minimum(pos, ov_ids.size - 1)] == target_ids)
    t_idx = np.nonzero(valid)[0]
    o_idx = pos[valid]
    if t_idx.size > 0:
        loc_aligned[t_idx] = ovlp["loc_idx"][o_idx]
        vol_aligned[t_idx] = ovlp["volumes"][o_idx]
        deloc_aligned[np.ix_(t_idx, t_idx)] = ovlp["deloc_matrix"][np.ix_(o_idx, o_idx)]
    return loc_aligned, deloc_aligned, vol_aligned
