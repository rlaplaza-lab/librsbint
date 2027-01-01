"""Canonical HDF5 v0.1 I/O and PySCF reference exporter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ._common import (
    SCHEMA_NAME,
    SCHEMA_VERSION,
    assemble_wavefunction_data,
    atomic_hdf5_write,
    build_basis_dict,
    decode_hdf5_attr,
    maybe_recover_natural_orbitals,
    unpack_spin_dm,
    write_hdf5_provenance,
)

SCHEMA_VERSION_PBC = "0.2"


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
    lattice_bohr: np.ndarray | None = None,
    pbc: tuple[bool, bool, bool] | np.ndarray | list[int] | None = None,
    grid: dict[str, Any] | None = None,
) -> Path:
    """Write a validated canonical librsbint HDF5 v0.1 (molecular) or v0.2 (PBC) file atomically."""
    dest = Path(path)

    z_int = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
    z_chg = np.ascontiguousarray(nuclear_charges, dtype=np.float64)
    coords = np.ascontiguousarray(coords_bohr, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] != z_int.shape[0]:
        raise ValueError("coords_bohr must have shape (natom, 3)")
    if z_chg.shape != z_int.shape:
        raise ValueError("nuclear_charges and atomic_numbers must have identical shape")

    is_pbc_file = (
        lattice_bohr is not None
        or grid is not None
        or (electronic is not None and "kpts_cart" in electronic)
    )

    with atomic_hdf5_write(dest) as f:
        if is_pbc_file:
            f.attrs["schema_version"] = SCHEMA_VERSION_PBC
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

        if lattice_bohr is not None:
            lat = np.ascontiguousarray(lattice_bohr, dtype=np.float64)
            if lat.shape != (3, 3):
                raise ValueError("lattice_bohr must have shape (3, 3)")
            d_lat = gsys.create_dataset("lattice_bohr", data=lat)
            d_lat.attrs["units"] = "bohr"
            d_lat.attrs["storage_order"] = "C rows=a1,a2,a3"
            pbc_arr = np.ascontiguousarray(
                [1, 1, 1] if pbc is None else [1 if x else 0 for x in pbc],
                dtype=np.int8,
            )
            gsys.create_dataset("pbc", data=pbc_arr)
            hash_inputs.extend([lat, pbc_arr])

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
                basis.get("normalization_convention", "pyscf_radial")
            )
            gbas.attrs["nao"] = int(basis["nao"])

        if electronic is not None:
            gel = f.create_group("electronic")
            if "kpts_cart" in electronic:
                el_specs: list[tuple[str, Any]] = [
                    ("kpts_cart", np.float64),
                    ("k_weights", np.float64),
                    ("overlap_k", np.complex128),
                    ("dm_k_alpha", np.complex128),
                    ("dm_k_beta", np.complex128),
                    ("mo_k_alpha", np.complex128),
                    ("mo_k_beta", np.complex128),
                    ("mo_occ_k_alpha", np.float64),
                    ("mo_occ_k_beta", np.float64),
                ]
                for key, el_dt in el_specs:
                    if key in electronic and electronic[key] is not None:
                        arr = np.ascontiguousarray(electronic[key], dtype=el_dt)
                        gel.create_dataset(key, data=arr)
                        hash_inputs.append(arr)
            else:
                for key in ("overlap", "dm_alpha", "dm_beta"):
                    if key in electronic and electronic[key] is not None:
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

        if grid is not None:
            ggrid = f.create_group("grid")
            for key in (
                "rho_a",
                "rho_b",
                "tau_a",
                "tau_b",
                "ref_grid",
                "kpts_cart",
                "k_weights",
                "occ_a",
                "occ_b",
                "u_a",
                "u_b",
            ):
                if key in grid and grid[key] is not None:
                    arr = np.ascontiguousarray(grid[key])
                    ggrid.create_dataset(key, data=arr)
                    hash_inputs.append(arr)
            for ak in ("is_restricted", "source_format"):
                if ak in grid:
                    ggrid.attrs[ak] = grid[ak]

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

        write_hdf5_provenance(f, hash_inputs=hash_inputs)

    return dest


def write_data_hdf5(path: str | Path, data: dict[str, Any]) -> Path:
    """Write a canonical librsbint data dict to HDF5 v0.1 (molecular) or v0.2 (PBC)."""
    s = data["system"]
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
        basis=data.get("basis"),
        electronic=data.get("electronic"),
        pairdensity=data.get("pairdensity"),
        lattice_bohr=s.get("lattice_bohr"),
        pbc=s.get("pbc"),
        grid=data.get("grid"),
    )


def read_state_hdf5(path: str | Path) -> dict[str, Any]:
    """Read and validate a canonical librsbint HDF5 v0.1 or v0.2 file."""
    src = Path(path)
    with h5py.File(src, "r") as f:
        schema_name = decode_hdf5_attr(f.attrs.get("schema_name"))
        schema_ver = decode_hdf5_attr(f.attrs.get("schema_version"))
        if schema_name != SCHEMA_NAME:
            raise ValueError(f"Unexpected HDF5 schema_name: {schema_name!r}")
        if schema_ver not in (SCHEMA_VERSION, SCHEMA_VERSION_PBC):
            raise ValueError(f"Unsupported HDF5 schema_version: {schema_ver!r}")

        gsys = f["system"]
        sys_out: dict[str, Any] = {
            "atomic_numbers": gsys["atomic_numbers"][:],
            "nuclear_charges": gsys["nuclear_charges"][:],
            "coords_bohr": gsys["coords"][:],
            "net_charge": float(gsys.attrs["net_charge"]),
            "spin_mult": int(gsys.attrs["spin_mult"]),
            "nuclear_repulsion": float(gsys.attrs["nuclear_repulsion"]),
            "method": str(decode_hdf5_attr(gsys.attrs.get("method", "unknown"))),
            "reference_e_total": float(gsys.attrs.get("reference_e_total", float("nan"))),
            "reference_e_xc": float(gsys.attrs.get("reference_e_xc", float("nan"))),
        }
        if "lattice_bohr" in gsys:
            sys_out["lattice_bohr"] = gsys["lattice_bohr"][:]
        if "pbc" in gsys:
            sys_out["pbc"] = tuple(bool(x) for x in gsys["pbc"][:])

        out: dict[str, Any] = {
            "schema_version": str(schema_ver),
            "system": sys_out,
            "provenance": (
                {k: decode_hdf5_attr(v) for k, v in f["provenance"].attrs.items()}
                if "provenance" in f
                else {}
            ),
        }

        for grp_name in ("basis", "electronic", "pairdensity", "grid"):
            if grp_name in f and (len(f[grp_name].keys()) > 0 or len(f[grp_name].attrs) > 0):
                g = f[grp_name]
                d = {k: g[k][:] for k in g}
                d.update({k: decode_hdf5_attr(v) for k, v in g.attrs.items()})
                out[grp_name] = d

    return out


def _extract_pyscf_mol_and_basis(mol: Any) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    """Extract canonical system, segmented Gaussian basis, and AO overlap from PySCF mol."""
    from pyscf import gto

    natom = mol.natm
    z_int = np.array([gto.charge(mol.atom_pure_symbol(i)) for i in range(natom)], dtype=np.int32)
    z_chg = np.array([float(mol.atom_charge(i)) for i in range(natom)], dtype=np.float64)
    coords = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)

    shell_centers: list[int] = []
    shell_ang_mom: list[int] = []
    shell_is_sph: list[int] = []
    shell_prim_offsets: list[int] = [0]
    prim_exps: list[float] = []
    prim_coeffs: list[float] = []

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
    }
    bas_dict = build_basis_dict(
        shell_centers=shell_centers,
        shell_ang_mom=shell_ang_mom,
        shell_is_spherical=shell_is_sph,
        shell_prim_offsets=shell_prim_offsets,
        prim_exponents=prim_exps,
        prim_coeffs=prim_coeffs,
        nao=int(mol.nao),
        normalization_convention="pyscf_radial",
    )
    return sys_dict, bas_dict, ovlp


def extract_pyscf_data(
    mol: Any,
    mf_or_dm: Any = None,
    *,
    dm: Any | None = None,
    dm_alpha: np.ndarray | None = None,
    dm_beta: np.ndarray | None = None,
    derive_natural_orbitals: bool = True,
    allow_non_idempotent_mos: bool = False,
) -> dict[str, Any]:
    """Extract canonical dicts from a PySCF mean-field, CASSCF/MP2, or raw AO density matrix."""
    if mf_or_dm is not None and not isinstance(mf_or_dm, (np.ndarray, tuple, list)):
        if hasattr(mf_or_dm, "fcisolver") and hasattr(mf_or_dm, "ncas"):
            return extract_pyscf_casscf_data(mol, mf_or_dm)
        if hasattr(mf_or_dm, "t2") and hasattr(mf_or_dm, "make_rdm2"):
            return extract_pyscf_mp2_data(mol, mf_or_dm)

    sys_dict, bas_dict, ovlp = _extract_pyscf_mol_and_basis(mol)
    n_a, n_b = mol.nelec

    dm_input = (
        dm
        if dm is not None
        else (mf_or_dm if isinstance(mf_or_dm, (np.ndarray, tuple, list)) else None)
    )
    if dm_input is not None or dm_alpha is not None or dm_beta is not None:
        dm_a, dm_b, is_restricted = unpack_spin_dm(dm_input, dm_alpha, dm_beta)
        tr_a = float(np.einsum("ij,ij->", dm_a, ovlp))
        tr_b = float(np.einsum("ij,ij->", dm_b, ovlp))
        mo_ca, mo_cb, mo_oa, mo_ob, is_idemp = maybe_recover_natural_orbitals(
            ovlp,
            dm_a,
            dm_b,
            is_restricted=is_restricted,
            derive=derive_natural_orbitals,
            allow_non_idempotent=allow_non_idempotent_mos,
        )
        return assemble_wavefunction_data(
            **sys_dict,
            basis=bas_dict,
            overlap=ovlp,
            dm_alpha=dm_a,
            dm_beta=dm_b,
            mo_coeff_alpha=mo_ca,
            mo_coeff_beta=mo_cb,
            mo_occ_alpha=mo_oa,
            mo_occ_beta=mo_ob,
            n_alpha=tr_a,
            n_beta=tr_b,
            is_restricted=is_restricted,
            method="pyscf_dm",
            source_format="pyscf_dm",
            metadata={"is_idempotent": is_idemp},
        )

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

    return assemble_wavefunction_data(
        **sys_dict,
        basis=bas_dict,
        overlap=ovlp,
        dm_alpha=dm_a,
        dm_beta=dm_b,
        mo_coeff_alpha=mo_ca,
        mo_coeff_beta=mo_cb,
        mo_occ_alpha=mo_oa,
        mo_occ_beta=mo_ob,
        n_alpha=float(n_a),
        n_beta=float(n_b),
        is_restricted=is_restricted,
        method=type(mf).__name__.lower(),
        source_format="pyscf",
        reference_e_total=float(mf.e_tot),
        functional_id=str(getattr(mf, "xc", "")),
    )


def export_pyscf_state(mol: Any, mf: Any, path: str | Path) -> Path:
    """Export a converged PySCF mean-field state to canonical librsbint HDF5 v0.1."""
    return write_data_hdf5(path, extract_pyscf_data(mol, mf))


def extract_pyscf_casscf_data(mol: Any, mc: Any) -> dict[str, Any]:
    """Extract canonical data + MO-space spin-summed 1-RDM & chemist 2-RDM from PySCF CASSCF."""
    if isinstance(mc.mo_coeff, tuple) or (
        isinstance(mc.mo_coeff, np.ndarray) and mc.mo_coeff.ndim == 3
    ):
        raise NotImplementedError("UCASSCF is not supported; use restricted-orbital CASSCF/CASCI")

    base = extract_pyscf_data(mol, mc._scf)
    ncore = int(mc.ncore)
    ncas = int(mc.ncas)
    nocc = ncore + ncas
    mo_full = np.ascontiguousarray(mc.mo_coeff, dtype=np.float64)
    mo_coeff = np.ascontiguousarray(mo_full[:, :nocc], dtype=np.float64)

    dm1_cas_raw, dm2_cas = mc.fcisolver.make_rdm12(mc.ci, ncas, mc.nelecas)
    dm1_cas = np.asarray(dm1_cas_raw, dtype=np.float64)
    dm2_cas_arr = np.asarray(dm2_cas, dtype=np.float64)

    dm1_mo = np.zeros((nocc, nocc), dtype=np.float64)
    dm2_mo = np.zeros((nocc, nocc, nocc, nocc), dtype=np.float64)

    if ncore > 0:
        core_idx = np.arange(ncore)
        dm1_mo[core_idx, core_idx] = 2.0
        dm2_mo[core_idx[:, None], core_idx[:, None], core_idx[None, :], core_idx[None, :]] += 4.0
        dm2_mo[core_idx[:, None], core_idx[None, :], core_idx[None, :], core_idx[:, None]] -= 2.0
        act = slice(ncore, nocc)
        dm2_mo[core_idx, core_idx, act, act] += 2.0 * dm1_cas[None, :, :]
        dm2_mo[act, act, core_idx, core_idx] += 2.0 * dm1_cas[:, :, None]
        dm2_mo[core_idx, act, act, core_idx] -= dm1_cas[None, :, :]
        dm2_mo[act, core_idx, core_idx, act] -= dm1_cas[:, None, :]

    act = slice(ncore, nocc)
    dm1_mo[act, act] = dm1_cas
    dm2_mo[act, act, act, act] = dm2_cas_arr

    is_open_shell = int(mol.spin) > 0
    if is_open_shell and hasattr(mc.fcisolver, "make_rdm1s"):
        dm1a_cas, dm1b_cas = mc.fcisolver.make_rdm1s(mc.ci, ncas, mc.nelecas)
        dm1a_mo = np.zeros((nocc, nocc), dtype=np.float64)
        dm1b_mo = np.zeros((nocc, nocc), dtype=np.float64)
        if ncore > 0:
            core_idx = np.arange(ncore)
            dm1a_mo[core_idx, core_idx] = 1.0
            dm1b_mo[core_idx, core_idx] = 1.0
        dm1a_mo[act, act] = np.asarray(dm1a_cas, dtype=np.float64)
        dm1b_mo[act, act] = np.asarray(dm1b_cas, dtype=np.float64)
        dm_a = np.ascontiguousarray(mo_coeff @ dm1a_mo @ mo_coeff.T, dtype=np.float64)
        dm_b = np.ascontiguousarray(mo_coeff @ dm1b_mo @ mo_coeff.T, dtype=np.float64)
        occ_a = np.ascontiguousarray(np.diag(dm1a_mo), dtype=np.float64)
        occ_b = np.ascontiguousarray(np.diag(dm1b_mo), dtype=np.float64)
    else:
        dm1_ao = mo_coeff @ dm1_mo @ mo_coeff.T
        dm_a = np.ascontiguousarray(0.5 * dm1_ao, dtype=np.float64)
        dm_b = dm_a.copy()
        occ_a = np.ascontiguousarray(0.5 * np.diag(dm1_mo), dtype=np.float64)
        occ_b = occ_a.copy()

    base["system"]["method"] = "casscf"
    base["system"]["reference_e_total"] = float(mc.e_tot)
    base["electronic"].update(
        {
            "dm_alpha": dm_a,
            "dm_beta": dm_b,
            "mo_coeff_alpha": mo_coeff,
            "mo_coeff_beta": mo_coeff.copy(),
            "mo_occ_alpha": occ_a,
            "mo_occ_beta": occ_b,
            "is_restricted": not is_open_shell,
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


def export_pyscf_casscf(mol: Any, mc: Any, path: str | Path) -> Path:
    """Export a PySCF CASSCF/CASCI state including 2-RDM to canonical librsbint HDF5 v0.1."""
    return write_data_hdf5(path, extract_pyscf_casscf_data(mol, mc))


def extract_pyscf_mp2_data(mol: Any, pt: Any) -> dict[str, Any]:
    """Extract canonical data + MO-space spin-summed 1-RDM & chemist 2-RDM from PySCF RMP2."""
    if isinstance(pt.mo_coeff, tuple) or (
        isinstance(pt.mo_coeff, np.ndarray) and pt.mo_coeff.ndim == 3
    ):
        raise NotImplementedError("UMP2 is not supported; use restricted RMP2")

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


def export_pyscf_mp2(mol: Any, pt: Any, path: str | Path) -> Path:
    """Export a PySCF RMP2 state including 2-RDM to canonical librsbint HDF5 v0.1."""
    return write_data_hdf5(path, extract_pyscf_mp2_data(mol, pt))
