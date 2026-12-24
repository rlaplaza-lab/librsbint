"""Example: Francisco et al. (2016) DFT-IQA (PBE) on H2O (STO-3G)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from pyscf import dft, gto

import librsbint as lr


def main() -> None:
    if not lr.features()["libxc"]:
        raise RuntimeError("Rebuild librsbint with Libxc to run DFT-IQA examples.")

    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf = dft.RKS(mol)
    mf.xc = "101,130"  # Libxc PBE (GGA_X_PBE + GGA_C_PBE)
    mf.grids.level = 3
    mf.kernel()

    with tempfile.TemporaryDirectory() as td:
        h5 = Path(td) / "h2o_pbe.h5"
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
                method="dft_pendas2016",
                functional="pbe",
                backend=backend,
                atol=1e-3,
                max_depth=5,
                max_points=35000,
            )
            print(
                f"H2O PBE DFT-IQA ({backend}): basins={res.basin_ids.size}, "
                f"E_xc={res.totals['e_xc_dft']:.6f} Eh (PySCF={mf.scf_summary['exc']:.6f} Eh)"
            )
            print(f"  lambda_A    : {res.lambda_scale}")
            print(f"  Additivity  : {res.diagnostics['dft_additivity_residual']:.2e} Eh")


if __name__ == "__main__":
    main()
