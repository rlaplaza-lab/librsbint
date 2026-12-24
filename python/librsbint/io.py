"""Canonical HDF5 v0.1 I/O and PySCF reference exporter."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ._ffi import build_summary, version

SCHEMA_NAME = "librsbint"
SCHEMA_VERSION = "0.1"


def _sha256_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(a.dtype.str.encode("ascii"))
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def write_state_hdf5(
    path: str | Path,
    *,
    atomic_numbers: np.ndarray,
    nuclear_charges: np.ndarray,
    coords_bohr: np.ndarray,
    net_charge: float,
    spin_mult: int,
    nuclear_repulsion: float,
    method: str = "unknown",
    reference_e_total: float = float("nan"),
    reference_e_xc: float = float("nan"),
    basis: dict[str, Any] | None = None,
    electronic: dict[str, Any] | None = None,
    pairdensity: dict[str, Any] | None = None,
) -> Path:
    """Write a validated canonical librsbint HDF5 v0.1 file atomically."""
    dest = Path(path)
    tmp = dest.with_suffix(dest.suffix + ".tmp")

    z_int = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
    z_chg = np.ascontiguousarray(nuclear_charges, dtype=np.float64)
    coords = np.ascontiguousarray(coords_bohr, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] != z_int.shape[0]:
        raise ValueError("coords_bohr must have shape (natom, 3)")
    if z_chg.shape != z_int.shape:
        raise ValueError("nuclear_charges and atomic_numbers must have identical shape")

    with h5py.File(tmp, "w") as f:
        f.attrs["schema_name"] = SCHEMA_NAME
        f.attrs["schema_version"] = SCHEMA_VERSION
        f.attrs["units_length"] = "bohr"
        f.attrs["units_energy"] = "hartree"
        f.attrs["units_charge"] = "e"

        gsys = f.create_group("system")
        d_z = gsys.create_dataset("atomic_numbers", data=z_int)
        d_z.attrs["units"] = "dimensionless"
        d_q = gsys.create_dataset("nuclear_charges", data=z_chg)
        d_q.attrs["units"] = "e"
        d_c = gsys.create_dataset("coords", data=coords)
        d_c.attrs["units"] = "bohr"
        d_c.attrs["storage_order"] = "C (natom, 3)"
        gsys.attrs["net_charge"] = float(net_charge)
        gsys.attrs["spin_mult"] = int(spin_mult)
        gsys.attrs["nuclear_repulsion"] = float(nuclear_repulsion)
        gsys.attrs["method"] = str(method)
        gsys.attrs["reference_e_total"] = float(reference_e_total)
        gsys.attrs["reference_e_xc"] = float(reference_e_xc)

        hash_inputs: list[np.ndarray] = [z_int, z_chg, coords]

        if basis is not None:
            gbas = f.create_group("basis")
            for key, dtype in [
                ("shell_centers", np.int32),
                ("shell_ang_mom", np.int32),
                ("shell_is_spherical", np.int8),
                ("shell_prim_offsets", np.int32),
                ("prim_exponents", np.float64),
                ("prim_coeffs", np.float64),
            ]:
                arr = np.ascontiguousarray(basis[key], dtype=dtype)
                gbas.create_dataset(key, data=arr)
                hash_inputs.append(arr)
            gbas.attrs["ao_ordering"] = str(basis.get("ao_ordering", "pyscf_cart"))
            gbas.attrs["spherical_convention"] = str(basis.get("spherical_convention", "pyscf_sph"))
            gbas.attrs["normalization_convention"] = str(
                basis.get("normalization_convention", "pyscf_gto")
            )
            gbas.attrs["nao"] = int(basis["nao"])

        if electronic is not None:
            gel = f.create_group("electronic")
            for key in ("overlap", "dm_alpha", "dm_beta"):
                arr = np.ascontiguousarray(electronic[key], dtype=np.float64)
                ds = gel.create_dataset(key, data=arr)
                ds.attrs["storage_order"] = "C (nao, nao)"
                hash_inputs.append(arr)
            for opt_key in ("mo_coeff_alpha", "mo_coeff_beta", "mo_occ_alpha", "mo_occ_beta"):
                if opt_key in electronic and electronic[opt_key] is not None:
                    arr = np.ascontiguousarray(electronic[opt_key], dtype=np.float64)
                    gel.create_dataset(opt_key, data=arr)
                    hash_inputs.append(arr)
            gel.attrs["is_complex"] = bool(electronic.get("is_complex", False))
            gel.attrs["n_alpha"] = float(electronic["n_alpha"])
            gel.attrs["n_beta"] = float(electronic["n_beta"])
            gel.attrs["is_restricted"] = bool(electronic.get("is_restricted", False))
            gel.attrs["method"] = str(electronic.get("method", method))
            gel.attrs["functional_id"] = str(electronic.get("functional_id", ""))

        # Standard empty schema groups for predictable inspection
        for grp in ("partition", "quadrature", "pairdensity", "results", "errors"):
            f.require_group(grp)

        if pairdensity is not None:
            gpd = f["pairdensity"]
            for key in ("dm1_mo", "dm2_mo"):
                if key in pairdensity and pairdensity[key] is not None:
                    arr = np.ascontiguousarray(pairdensity[key], dtype=np.float64)
                    ds = gpd.create_dataset(key, data=arr)
                    ds.attrs["storage_order"] = "C"
                    hash_inputs.append(arr)
            gpd.attrs["tensor_ordering"] = str(pairdensity.get("tensor_ordering", "chemist"))
            gpd.attrs["normalization"] = str(pairdensity.get("normalization", "N(N-1)"))
            gpd.attrs["spin_convention"] = str(pairdensity.get("spin_convention", "spin_summed"))
            gpd.attrs["method"] = str(pairdensity.get("method", method))

        gprov = f.create_group("provenance")
        try:
            ver_str = ".".join(str(x) for x in version())
            summary = build_summary()
        except Exception:
            ver_str = "0.1.0"
            summary = "python-only"
        gprov.attrs["library_version"] = ver_str
        gprov.attrs["build_summary"] = summary
        gprov.attrs["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        gprov.attrs["sha256_inputs"] = _sha256_arrays(*hash_inputs)

    tmp.replace(dest)
    return dest


def read_state_hdf5(path: str | Path) -> dict[str, Any]:
    """Read and validate a canonical librsbint HDF5 v0.1 file."""
    src = Path(path)
    with h5py.File(src, "r") as f:
        if f.attrs.get("schema_name") != SCHEMA_NAME:
            raise ValueError(f"Unexpected HDF5 schema_name: {f.attrs.get('schema_name')!r}")
        if f.attrs.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported HDF5 schema_version: {f.attrs.get('schema_version')!r}")

        gsys = f["system"]
        out: dict[str, Any] = {
            "schema_version": str(f.attrs["schema_version"]),
            "system": {
                "atomic_numbers": gsys["atomic_numbers"][:],
                "nuclear_charges": gsys["nuclear_charges"][:],
                "coords_bohr": gsys["coords"][:],
                "net_charge": float(gsys.attrs["net_charge"]),
                "spin_mult": int(gsys.attrs["spin_mult"]),
                "nuclear_repulsion": float(gsys.attrs["nuclear_repulsion"]),
                "method": str(gsys.attrs.get("method", "unknown")),
                "reference_e_total": float(gsys.attrs.get("reference_e_total", float("nan"))),
                "reference_e_xc": float(gsys.attrs.get("reference_e_xc", float("nan"))),
            },
            "provenance": dict(f["provenance"].attrs) if "provenance" in f else {},
        }

        if "basis" in f and len(f["basis"].keys()) > 0:
            gbas = f["basis"]
            out["basis"] = {k: gbas[k][:] for k in gbas}
            out["basis"].update({k: gbas.attrs[k] for k in gbas.attrs})

        if "electronic" in f and len(f["electronic"].keys()) > 0:
            gel = f["electronic"]
            out["electronic"] = {k: gel[k][:] for k in gel}
            out["electronic"].update({k: gel.attrs[k] for k in gel.attrs})

        if "pairdensity" in f and len(f["pairdensity"].keys()) > 0:
            gpd = f["pairdensity"]
            out["pairdensity"] = {k: gpd[k][:] for k in gpd}
            out["pairdensity"].update({k: gpd.attrs[k] for k in gpd.attrs})

    return out


def _extract_pyscf_mol_and_basis(mol) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    """Extract canonical system, segmented Gaussian basis, and AO overlap from PySCF mol."""
    from pyscf import gto

    natom = mol.natm
    z_int = np.array([mol.atom_charge(i) for i in range(natom)], dtype=np.int32)
    z_chg = np.array([float(mol.atom_charge(i)) for i in range(natom)], dtype=np.float64)
    coords = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)

    shell_centers = []
    shell_ang_mom = []
    shell_is_sph = []
    shell_prim_offsets = [0]
    prim_exps = []
    prim_coeffs = []

    is_sph = 0 if mol.cart else 1
    for ish in range(mol.nbas):
        atom_id = int(mol.bas_atom(ish))
        ang_l = int(mol.bas_angular(ish))
        exps = np.asarray(mol.bas_exp(ish), dtype=np.float64)
        nprim = int(mol.bas_nprim(ish))
        nctr = int(mol.bas_nctr(ish))
        ptr_c = int(mol._bas[ish, gto.PTR_COEFF])
        c_env = np.asarray(mol._env[ptr_c : ptr_c + nprim * nctr], dtype=np.float64).reshape(
            nctr, nprim
        )
        for ictr in range(nctr):
            shell_centers.append(atom_id)
            shell_ang_mom.append(ang_l)
            shell_is_sph.append(is_sph)
            prim_exps.extend(exps.tolist())
            prim_coeffs.extend(c_env[ictr].tolist())
            shell_prim_offsets.append(len(prim_exps))

    ovlp = np.ascontiguousarray(mol.intor("int1e_ovlp"), dtype=np.float64)
    sys_dict: dict[str, Any] = {
        "atomic_numbers": z_int,
        "nuclear_charges": z_chg,
        "coords_bohr": coords,
        "net_charge": float(mol.charge),
        "spin_mult": int(mol.spin + 1),
        "nuclear_repulsion": float(mol.energy_nuc()),
        "method": "pyscf",
        "reference_e_total": float("nan"),
        "reference_e_xc": float("nan"),
    }
    bas_dict: dict[str, Any] = {
        "shell_centers": np.array(shell_centers, dtype=np.int32),
        "shell_ang_mom": np.array(shell_ang_mom, dtype=np.int32),
        "shell_is_spherical": np.array(shell_is_sph, dtype=np.int8),
        "shell_prim_offsets": np.array(shell_prim_offsets, dtype=np.int32),
        "prim_exponents": np.array(prim_exps, dtype=np.float64),
        "prim_coeffs": np.array(prim_coeffs, dtype=np.float64),
        "ao_ordering": "pyscf_cart",
        "spherical_convention": "pyscf_sph",
        "normalization_convention": "pyscf_radial",
        "nao": int(mol.nao),
    }
    return sys_dict, bas_dict, ovlp


def extract_pyscf_data(
    mol,
    mf_or_dm=None,
    *,
    dm: Any | None = None,
    dm_alpha: np.ndarray | None = None,
    dm_beta: np.ndarray | None = None,
    derive_natural_orbitals: bool = True,
    allow_non_idempotent_mos: bool = False,
) -> dict[str, Any]:
    """Extract canonical dicts from a PySCF mean-field, CASSCF/MP2, or raw AO density matrix.

    Accepts:
      - ``extract_pyscf_data(mol, mf)`` for RHF/UHF/ROHF/RKS/UKS/ROKS
      - ``extract_pyscf_data(mol, mc)`` for CASSCF/CASCI (attaches ``pairdensity``)
      - ``extract_pyscf_data(mol, pt)`` for RMP2 (attaches ``pairdensity``)
      - ``extract_pyscf_data(mol, dm)`` or ``dm_alpha=...``, ``dm_beta=...`` for raw AO DMs
    """
    from .adapters._overlap import recover_natural_orbitals

    # Route correlated PySCF objects automatically when passed directly
    if mf_or_dm is not None and not isinstance(mf_or_dm, (np.ndarray, tuple, list)):
        if hasattr(mf_or_dm, "fcisolver") and hasattr(mf_or_dm, "ncas"):
            return extract_pyscf_casscf_data(mol, mf_or_dm)
        if hasattr(mf_or_dm, "t2") and hasattr(mf_or_dm, "make_rdm2"):
            return extract_pyscf_mp2_data(mol, mf_or_dm)

    sys_dict, bas_dict, ovlp = _extract_pyscf_mol_and_basis(mol)
    n_a, n_b = mol.nelec

    # Raw density-matrix pathway
    dm_input = (
        dm
        if dm is not None
        else (mf_or_dm if isinstance(mf_or_dm, (np.ndarray, tuple, list)) else None)
    )
    if dm_input is not None or dm_alpha is not None or dm_beta is not None:
        if dm_alpha is not None and dm_beta is not None:
            dm_a = np.ascontiguousarray(dm_alpha, dtype=np.float64)
            dm_b = np.ascontiguousarray(dm_beta, dtype=np.float64)
            is_restricted = False
        elif dm_input is not None:
            if isinstance(dm_input, (tuple, list)):
                dm_a = np.ascontiguousarray(dm_input[0], dtype=np.float64)
                dm_b = np.ascontiguousarray(dm_input[1], dtype=np.float64)
                is_restricted = False
            else:
                dm_arr = np.ascontiguousarray(dm_input, dtype=np.float64)
                if dm_arr.ndim == 3 and dm_arr.shape[0] == 2:
                    dm_a, dm_b = dm_arr[0].copy(), dm_arr[1].copy()
                    is_restricted = False
                elif dm_arr.ndim == 2:
                    dm_a = np.ascontiguousarray(0.5 * dm_arr, dtype=np.float64)
                    dm_b = dm_a.copy()
                    is_restricted = True
                else:
                    raise ValueError(f"Unsupported PySCF density matrix shape: {dm_arr.shape}")
        else:
            raise ValueError("Provide both dm_alpha and dm_beta, or a single dm")

        tr_a = float(np.einsum("ij,ij->", dm_a, ovlp))
        tr_b = float(np.einsum("ij,ij->", dm_b, ovlp))

        mo_ca: np.ndarray | None = None
        mo_cb: np.ndarray | None = None
        mo_oa: np.ndarray | None = None
        mo_ob: np.ndarray | None = None
        is_idemp = False
        if derive_natural_orbitals:
            ca_no, oa_no, idemp_a, _ = recover_natural_orbitals(ovlp, dm_a)
            if is_restricted:
                cb_no, ob_no, idemp_b = ca_no.copy(), oa_no.copy(), idemp_a
            else:
                cb_no, ob_no, idemp_b, _ = recover_natural_orbitals(ovlp, dm_b)
            is_idemp = bool(idemp_a and idemp_b)
            if is_idemp or allow_non_idempotent_mos:
                mo_ca, mo_oa = ca_no, oa_no
                mo_cb, mo_ob = cb_no, ob_no

        sys_dict["method"] = "pyscf_dm"
        return {
            "system": sys_dict,
            "basis": bas_dict,
            "electronic": {
                "overlap": ovlp,
                "dm_alpha": dm_a,
                "dm_beta": dm_b,
                "mo_coeff_alpha": mo_ca,
                "mo_coeff_beta": mo_cb,
                "mo_occ_alpha": mo_oa,
                "mo_occ_beta": mo_ob,
                "n_alpha": tr_a,
                "n_beta": tr_b,
                "is_restricted": is_restricted,
                "is_complex": False,
                "method": "pyscf_dm",
                "functional_id": "",
            },
            "metadata": {
                "source_format": "pyscf_dm",
                "is_idempotent": is_idemp,
            },
        }

    if mf_or_dm is None:
        raise ValueError("Provide a PySCF mean-field/correlated object or AO density matrix")

    mf = mf_or_dm
    dm_mf = mf.make_rdm1()
    if isinstance(dm_mf, tuple) or (isinstance(dm_mf, np.ndarray) and dm_mf.ndim == 3):
        dm_a = np.ascontiguousarray(dm_mf[0], dtype=np.float64)
        dm_b = np.ascontiguousarray(dm_mf[1], dtype=np.float64)
        is_restricted = False
        mo_c = mf.mo_coeff
        mo_o = mf.mo_occ
        if isinstance(mo_c, tuple) or (isinstance(mo_c, np.ndarray) and mo_c.ndim == 3):
            mo_ca = np.ascontiguousarray(mo_c[0], dtype=np.float64)
            mo_cb = np.ascontiguousarray(mo_c[1], dtype=np.float64)
            mo_oa = np.ascontiguousarray(mo_o[0], dtype=np.float64)
            mo_ob = np.ascontiguousarray(mo_o[1], dtype=np.float64)
        else:
            # ROHF/ROKS: shared mo_coeff, mo_occ in {0, 1, 2}
            mo_ca = np.ascontiguousarray(mo_c, dtype=np.float64)
            mo_cb = mo_ca.copy()
            mo_o_arr = np.asarray(mo_o, dtype=np.float64)
            mo_oa = np.ascontiguousarray(np.minimum(1.0, mo_o_arr), dtype=np.float64)
            mo_ob = np.ascontiguousarray(np.maximum(0.0, mo_o_arr - 1.0), dtype=np.float64)
    else:
        dm_a = np.ascontiguousarray(0.5 * dm_mf, dtype=np.float64)
        dm_b = dm_a.copy()
        is_restricted = True
        mo_ca = np.ascontiguousarray(mf.mo_coeff, dtype=np.float64)
        mo_cb = mo_ca.copy()
        mo_oa = np.ascontiguousarray(0.5 * mf.mo_occ, dtype=np.float64)
        mo_ob = mo_oa.copy()

    sys_dict["method"] = type(mf).__name__.lower()
    sys_dict["reference_e_total"] = float(mf.e_tot)
    return {
        "system": sys_dict,
        "basis": bas_dict,
        "electronic": {
            "overlap": ovlp,
            "dm_alpha": dm_a,
            "dm_beta": dm_b,
            "mo_coeff_alpha": mo_ca,
            "mo_coeff_beta": mo_cb,
            "mo_occ_alpha": mo_oa,
            "mo_occ_beta": mo_ob,
            "n_alpha": float(n_a),
            "n_beta": float(n_b),
            "is_restricted": is_restricted,
            "is_complex": False,
            "method": type(mf).__name__.lower(),
            "functional_id": str(getattr(mf, "xc", "")),
        },
        "metadata": {"source_format": "pyscf"},
    }


def export_pyscf_state(mol, mf, path: str | Path) -> Path:
    """Export a converged PySCF mean-field state to canonical librsbint HDF5 v0.1."""
    data = extract_pyscf_data(mol, mf)
    s = data["system"]
    return write_state_hdf5(
        path,
        atomic_numbers=s["atomic_numbers"],
        nuclear_charges=s["nuclear_charges"],
        coords_bohr=s["coords_bohr"],
        net_charge=s["net_charge"],
        spin_mult=s["spin_mult"],
        nuclear_repulsion=s["nuclear_repulsion"],
        method=s["method"],
        reference_e_total=s["reference_e_total"],
        basis=data["basis"],
        electronic=data["electronic"],
    )


def extract_pyscf_casscf_data(mol, mc) -> dict[str, Any]:
    """Extract canonical data + MO-space spin-summed 1-RDM & chemist 2-RDM from PySCF CASSCF."""
    base = extract_pyscf_data(mol, mc._scf)
    mo_coeff = np.ascontiguousarray(mc.mo_coeff, dtype=np.float64)
    nmo = mo_coeff.shape[1]
    ncore = int(mc.ncore)
    ncas = int(mc.ncas)

    dm1_cas, dm2_cas = mc.fcisolver.make_rdm12(mc.ci, ncas, mc.nelecas)
    dm1_mo = np.zeros((nmo, nmo), dtype=np.float64)
    dm2_mo = np.zeros((nmo, nmo, nmo, nmo), dtype=np.float64)

    for i in range(ncore):
        dm1_mo[i, i] = 2.0
    dm1_mo[ncore : ncore + ncas, ncore : ncore + ncas] = dm1_cas

    for i in range(ncore):
        for j in range(ncore):
            dm2_mo[i, i, j, j] += 4.0
            dm2_mo[i, j, j, i] -= 2.0
    for i in range(ncore):
        for u in range(ncas):
            for v in range(ncas):
                uu, vv = ncore + u, ncore + v
                dm2_mo[i, i, uu, vv] += 2.0 * dm1_cas[u, v]
                dm2_mo[uu, vv, i, i] += 2.0 * dm1_cas[u, v]
                dm2_mo[i, uu, vv, i] -= dm1_cas[u, v]
                dm2_mo[uu, i, i, vv] -= dm1_cas[u, v]
    dm2_mo[
        ncore : ncore + ncas, ncore : ncore + ncas, ncore : ncore + ncas, ncore : ncore + ncas
    ] = dm2_cas

    dm1_ao = mo_coeff @ dm1_mo @ mo_coeff.T
    dm_a = np.ascontiguousarray(0.5 * dm1_ao, dtype=np.float64)
    occ_half = np.ascontiguousarray(0.5 * np.diag(dm1_mo), dtype=np.float64)

    base["system"]["method"] = "casscf"
    base["system"]["reference_e_total"] = float(mc.e_tot)
    base["electronic"].update(
        {
            "dm_alpha": dm_a,
            "dm_beta": dm_a.copy(),
            "mo_coeff_alpha": mo_coeff,
            "mo_coeff_beta": mo_coeff.copy(),
            "mo_occ_alpha": occ_half,
            "mo_occ_beta": occ_half.copy(),
            "is_restricted": True,
            "method": "casscf",
        }
    )
    base["pairdensity"] = {
        "dm1_mo": np.ascontiguousarray(dm1_mo, dtype=np.float64),
        "dm2_mo": np.ascontiguousarray(dm2_mo, dtype=np.float64),
        "tensor_ordering": "chemist",
        "normalization": "N(N-1)",
        "spin_convention": "spin_summed",
        "method": "casscf",
    }
    return base


def export_pyscf_casscf(mol, mc, path: str | Path) -> Path:
    """Export a PySCF CASSCF/CASCI state including 2-RDM to canonical librsbint HDF5 v0.1."""
    data = extract_pyscf_casscf_data(mol, mc)
    s = data["system"]
    return write_state_hdf5(
        path,
        atomic_numbers=s["atomic_numbers"],
        nuclear_charges=s["nuclear_charges"],
        coords_bohr=s["coords_bohr"],
        net_charge=s["net_charge"],
        spin_mult=s["spin_mult"],
        nuclear_repulsion=s["nuclear_repulsion"],
        method=s["method"],
        reference_e_total=s["reference_e_total"],
        basis=data["basis"],
        electronic=data["electronic"],
        pairdensity=data["pairdensity"],
    )


def extract_pyscf_mp2_data(mol, pt) -> dict[str, Any]:
    """Extract canonical data + MO-space spin-summed 1-RDM & chemist 2-RDM from PySCF RMP2."""
    base = extract_pyscf_data(mol, pt._scf)
    mo_coeff = np.ascontiguousarray(pt.mo_coeff, dtype=np.float64)
    dm1_mo = np.ascontiguousarray(pt.make_rdm1(), dtype=np.float64)
    dm2_mo = np.ascontiguousarray(pt.make_rdm2(), dtype=np.float64)

    dm1_ao = mo_coeff @ dm1_mo @ mo_coeff.T
    dm_a = np.ascontiguousarray(0.5 * dm1_ao, dtype=np.float64)
    occ_half = np.ascontiguousarray(0.5 * np.diag(dm1_mo), dtype=np.float64)

    base["system"]["method"] = "mp2"
    base["system"]["reference_e_total"] = float(pt.e_tot)
    base["electronic"].update(
        {
            "dm_alpha": dm_a,
            "dm_beta": dm_a.copy(),
            "mo_coeff_alpha": mo_coeff,
            "mo_coeff_beta": mo_coeff.copy(),
            "mo_occ_alpha": occ_half,
            "mo_occ_beta": occ_half.copy(),
            "is_restricted": True,
            "method": "mp2",
        }
    )
    base["pairdensity"] = {
        "dm1_mo": dm1_mo,
        "dm2_mo": dm2_mo,
        "tensor_ordering": "chemist",
        "normalization": "N(N-1)",
        "spin_convention": "spin_summed",
        "method": "mp2",
    }
    return base


def export_pyscf_mp2(mol, pt, path: str | Path) -> Path:
    """Export a PySCF RMP2 state including 2-RDM to canonical librsbint HDF5 v0.1."""
    data = extract_pyscf_mp2_data(mol, pt)
    s = data["system"]
    return write_state_hdf5(
        path,
        atomic_numbers=s["atomic_numbers"],
        nuclear_charges=s["nuclear_charges"],
        coords_bohr=s["coords_bohr"],
        net_charge=s["net_charge"],
        spin_mult=s["spin_mult"],
        nuclear_repulsion=s["nuclear_repulsion"],
        method=s["method"],
        reference_e_total=s["reference_e_total"],
        basis=data["basis"],
        electronic=data["electronic"],
        pairdensity=data["pairdensity"],
    )
