"""Golden AIM-IQA and ELF-IQA regression suite across diverse point groups and methods.

Locked reference values in ``golden_iqa_refs.json`` were generated on CSIC Drago using
out-of-the-box ``librsbint`` defaults (``quality="standard"``, ``use_symmetry=True``,
``backend="auto"``, ``cutcell_mode="implicit"``, ``isdf_mode="auto"``) across 9 point
groups (Cinfv, Dinfh, C2v, C3v, D2h, Td) and RHF/UHF, PBE0 (RKS/UKS), and CASSCF(6,6)
wavefunctions.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import librsbint as lr

pyscf = pytest.importorskip("pyscf")
from pyscf import dft, gto, mcscf, scf  # noqa: E402

_REFS_PATH = Path(__file__).with_name("golden_iqa_refs.json")
_REFS: dict[str, Any] = json.loads(_REFS_PATH.read_text(encoding="utf-8"))
_AIM_CASE_IDS: list[str] = list(_REFS["aim_cases"])
_ELF_CASE_IDS: list[str] = list(_REFS["elf_cases"])

_SYM_AUDIT_KEYS = (
    "max_pop_orbit_spread",
    "max_kinetic_orbit_spread",
    "max_e_self_orbit_spread",
    "max_e_inter_orbit_spread",
    "max_deloc_orbit_spread",
    "max_j_orbit_spread",
    "max_x_orbit_spread",
    "max_ven_orbit_spread",
)

_PYSCF_CACHE: dict[str, tuple[Any, Any]] = {}


def _build_pyscf_case(case_id: str, spec: dict[str, Any]) -> tuple[Any, Any]:
    """Reconstruct the exact PySCF (mol, mf_or_mc) wavefunction with session caching."""
    cached = _PYSCF_CACHE.get(case_id)
    if cached is not None:
        return cached

    mol = gto.M(
        atom=spec["atom_bohr"],
        basis=spec["basis"],
        charge=int(spec["charge"]),
        spin=int(spec["spin"]),
        unit="Bohr",
        verbose=0,
    )
    method = str(spec["method"])
    conv_tol = float(spec.get("conv_tol", 1e-11))
    is_open = int(spec["spin"]) > 0

    if method == "hf":
        obj = scf.UHF(mol) if is_open else scf.RHF(mol)
        obj.conv_tol = conv_tol
        obj.kernel()
        if not obj.converged:
            obj = obj.newton().run()
        assert obj.converged
    elif "libxc_code" in spec:
        obj = dft.UKS(mol) if is_open else dft.RKS(mol)
        obj.xc = str(spec["libxc_code"])
        obj.grids.level = int(spec.get("dft_grid_level", 5))
        obj.conv_tol = conv_tol
        obj.kernel()
        if not obj.converged:
            obj = obj.newton().run()
        assert obj.converged
    elif method == "casscf":
        ncas, nelecas = (int(x) for x in spec["cas_space"])
        mf = scf.RHF(mol)
        mf.conv_tol = conv_tol
        mf.kernel()
        assert mf.converged
        obj = mcscf.CASSCF(mf, ncas, nelecas)
        obj.conv_tol = conv_tol
        obj.kernel()
        assert obj.converged
    else:
        raise ValueError(f"Unsupported golden reference method {method!r}")

    _PYSCF_CACHE[case_id] = (mol, obj)
    return mol, obj


def _iqa_method_kwargs(spec: dict[str, Any], *, partition_kind: str) -> dict[str, Any]:
    method = str(spec["method"])
    kwargs: dict[str, Any] = {"quality": "standard"}
    if partition_kind == "elf":
        kwargs["nuclear_policy"] = "separate"
    if "functional" in spec:
        kwargs.update({"method": "dft_pendas2016", "functional": str(spec["functional"])})
        if partition_kind == "elf":
            kwargs["allow_experimental_non_atomic"] = True
    elif method == "casscf":
        kwargs.update({"method": "rdm", "tol_invariant": 1e-8})
    else:
        kwargs["method"] = "hf"
    return kwargs


def _base_elf_label(label: str) -> str:
    """Strip numeric duplicate suffix (e.g. ``V(O1)_1`` -> ``V(O1)``) for canonical matching."""
    return re.sub(r"_\d+$", "", label)


def _canonical_elf_rows(
    syn_types: list[str],
    labels: list[str],
    pops: np.ndarray | list[float],
    var: np.ndarray | list[float],
    j_diag: np.ndarray | list[float],
    x_diag: np.ndarray | list[float],
) -> list[tuple[str, str, float, float, float, float]]:
    """Sort ELF basins canonically so equivalent-basin index permutations stay invariant."""
    rows = [
        (
            str(st),
            _base_elf_label(str(lbl)),
            float(p),
            float(v),
            float(jd),
            float(xd),
        )
        for st, lbl, p, v, jd, xd in zip(syn_types, labels, pops, var, j_diag, x_diag, strict=True)
    ]
    return sorted(rows, key=lambda r: (r[0], r[1], round(r[2], 3), round(r[4], 3)))


@pytest.mark.parametrize("case_id", _AIM_CASE_IDS)
def test_golden_aim_iqa_defaults(case_id: str) -> None:
    """Verify out-of-the-box AIM-IQA defaults against locked Drago golden references."""
    spec = _REFS["cases"][case_id]
    if "functional" in spec and not lr.features()["libxc"]:
        pytest.skip("librsbint built without Libxc")

    ref_comp = spec["components_eh"]
    ref_aim = spec["aim"]["standard"]
    mol, obj = _build_pyscf_case(case_id, spec)

    with lr.from_pyscf(mol, obj) as wf, wf.partition("aim", ngrid_axis=11) as part:
        bsym = part.symmetry(wf)
        res = wf.run_iqa(part, **_iqa_method_kwargs(spec, partition_kind="aim"))
        aud = res.audit(
            expected_electrons=float(ref_comp["n_elec"]),
            reference_e_total=float(ref_comp["E_tot"]),
            symmetry=bsym,
        )

    assert int(res.basin_ids.size) == int(ref_aim["nbasins"])
    assert list(res.basin_labels) == list(ref_aim["basin_labels"])
    assert aud["assembly_residual"] < 1e-11
    assert abs(float(np.sum(res.populations)) - float(ref_comp["n_elec"])) < 2e-3
    assert abs(res.totals["e_total_assembled"] - float(ref_comp["E_tot"])) < 3e-3
    assert abs(res.totals["e_hartree"] - float(ref_comp["E_H"])) < 2e-3

    # Exact point-group invariance across every symmetric orbit
    if bsym is not None and bsym.n_orbits < int(res.basin_ids.size):
        for key in _SYM_AUDIT_KEYS:
            assert aud[key] < 1e-12, f"{case_id}: {key}={aud[key]}"

    # Basin-resolved parity against Drago golden reference
    # (allow slight headroom for 2Pi radical azimuthal orientation on Cartesian octree)
    assert np.allclose(res.populations, ref_aim["populations"], atol=2.5e-3)
    assert np.allclose(res.e_self, ref_aim["e_self"], atol=3e-3)
    if spec["method"] != "casscf":
        assert np.allclose(res.loc_idx, ref_aim["loc_idx"], atol=3.5e-3)

    for i, j, ei_ref, vc_ref, vx_ref, di_ref in ref_aim["e_inter_upper"]:
        assert abs(float(res.e_inter[i, j]) - ei_ref) < 3e-3
        assert abs(float(res.v_cl[i, j]) - vc_ref) < 3e-3
        assert abs(float(res.v_xc[i, j]) - vx_ref) < 3e-3
        if spec["method"] != "casscf":
            assert abs(float(res.deloc_matrix[i, j]) - di_ref) < 3e-3


@pytest.mark.parametrize("case_id", _ELF_CASE_IDS)
def test_golden_elf_iqa_defaults(case_id: str) -> None:
    """Verify out-of-the-box ELF-IQA defaults and Silvi statistics against Drago golden refs."""
    spec = _REFS["cases"][case_id]
    if "functional" in spec and not lr.features()["libxc"]:
        pytest.skip("librsbint built without Libxc")

    ref_comp = spec["components_eh"]
    ref_elf = spec["elf"]["standard"]
    mol, obj = _build_pyscf_case(case_id, spec)

    with lr.from_pyscf(mol, obj) as wf, wf.partition("elf", ngrid_axis=13) as part:
        bsym = part.symmetry(wf)
        res = wf.run_iqa(part, **_iqa_method_kwargs(spec, partition_kind="elf"))
        aud = res.audit(
            expected_electrons=float(ref_comp["n_elec"]),
            reference_e_total=float(ref_comp["E_tot"]),
            symmetry=bsym,
        )
        attr = part.attractors()
        attr_ids = np.asarray(attr["basin_ids"], dtype=np.int64)
        _, all_syn = lr.classify_elf_basins(wf.system, attr)
        syn_map = {int(b): s for b, s in zip(attr_ids, all_syn, strict=True)}
        syn_types = [syn_map.get(int(b), "unknown") for b in res.basin_ids]

    assert int(res.basin_ids.size) == int(ref_elf["nbasins"])
    assert Counter(syn_types) == Counter(ref_elf["synaptic_types"])
    assert abs(float(np.sum(res.populations)) - float(ref_comp["n_elec"])) < 1e-2
    assert abs(res.totals["e_total_components"] - float(ref_comp["E_tot"])) < 1e-2
    assert abs(res.totals["e_hartree"] - float(ref_elf["totals"]["e_hartree"])) < 5e-3
    ref_tot_elf = float(ref_elf["totals"]["e_total_components"])
    assert abs(res.totals["e_total_components"] - ref_tot_elf) < 5e-3

    if bsym is not None and bsym.n_orbits < int(res.basin_ids.size):
        assert aud["max_pop_orbit_spread"] < 1e-12
        assert aud["max_j_orbit_spread"] < 1e-12
        assert aud["max_x_orbit_spread"] < 1e-12

    var = res.populations - res.loc_idx
    lam_f = np.where(res.populations > 1e-12, var / np.maximum(res.populations, 1e-12), 0.0)
    if spec["method"] != "casscf":
        assert np.all(var > 0.0)
        assert np.all((lam_f > 0.0) & (lam_f < 1.0))

    got_rows = _canonical_elf_rows(
        syn_types,
        list(res.basin_labels),
        res.populations,
        var,
        np.diag(res.j_matrix),
        np.diag(res.x_matrix),
    )
    ref_rows = _canonical_elf_rows(
        ref_elf["synaptic_types"],
        ref_elf["basin_labels"],
        ref_elf["populations"],
        ref_elf["variance"],
        ref_elf["j_diag"],
        ref_elf["x_diag"],
    )
    assert len(got_rows) == len(ref_rows)
    for got, ref in zip(got_rows, ref_rows, strict=True):
        assert got[0] == ref[0]
        assert abs(got[2] - ref[2]) < 5e-3, f"{case_id} pop {got} vs {ref}"
        if spec["method"] != "casscf":
            assert abs(got[3] - ref[3]) < 5e-3, f"{case_id} var {got} vs {ref}"
        assert abs(got[4] - ref[4]) < 8e-3, f"{case_id} j_diag {got} vs {ref}"
        assert abs(got[5] - ref[5]) < 8e-3, f"{case_id} x_diag {got} vs {ref}"
