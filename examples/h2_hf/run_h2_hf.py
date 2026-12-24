"""Example: Hartree-Fock IQA decomposition of H2 (STO-3G) compared to PySCF."""

from __future__ import annotations

import tempfile
from pathlib import Path

from pyscf import gto, scf

import librsbint as lr


def main() -> None:
    mol = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()

    with tempfile.TemporaryDirectory() as td:
        h5 = Path(td) / "h2_hf.h5"
        lr.export_pyscf_state(mol, mf, h5)
        with (
            lr.System.from_hdf5(h5) as sys_obj,
            lr.GaussianBasis.from_hdf5(h5) as bas_obj,
            lr.ElectronicState.from_hdf5(h5) as st_obj,
            lr.Partition.qtaim(sys_obj, bas_obj, st_obj, ngrid_axis=9) as part,
        ):
            backend = "fmm" if lr.features()["fmm3d"] else "direct"
            res = lr.run_iqa(
                sys_obj,
                bas_obj,
                st_obj,
                part,
                method="hf",
                backend=backend,
                atol=3e-4,
                max_depth=5,
                max_points=30000,
            )
            aud = res.audit(expected_electrons=2.0, reference_e_total=mf.e_tot)
            print(
                f"H2 HF-IQA ({backend}): E_assembled={res.totals['e_total_assembled']:.6f} Eh, "
                f"PySCF={mf.e_tot:.6f} Eh, |dE|={aud['ref_energy_diff']:.2e} Eh"
            )
            print(f"  Populations : {res.populations}")
            print(f"  E_self      : {res.e_self}")
            print(f"  V_cl(0,1)   : {res.v_cl[0, 1]:.6f} Eh, V_xc(0,1): {res.v_xc[0, 1]:.6f} Eh")


if __name__ == "__main__":
    main()
