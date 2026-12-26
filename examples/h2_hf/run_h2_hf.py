"""Example: Hartree-Fock IQA decomposition of H2 (STO-3G) compared to PySCF."""

from __future__ import annotations

from pyscf import gto, scf

import librsbint as lr


def main() -> None:
    mol = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", basis="sto-3g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).run()

    with lr.from_pyscf(mol, mf) as wf, wf.partition("aim", ngrid_axis=9) as part:
        res = wf.run_iqa(
            part,
            method="hf",
            backend="auto",
            atol=3e-4,
            max_depth=5,
            max_points=30000,
        )
        aud = res.audit(expected_electrons=2.0, reference_e_total=mf.e_tot)
        print(
            f"H2 HF-IQA ({res.backend}): E_assembled={res.totals['e_total_assembled']:.6f} Eh, "
            f"PySCF={mf.e_tot:.6f} Eh, |dE|={aud['ref_energy_diff']:.2e} Eh"
        )
        print(f"  Populations : {res.populations}")
        print(f"  E_self      : {res.e_self}")
        print(f"  V_cl(0,1)   : {res.v_cl[0, 1]:.6f} Eh, V_xc(0,1): {res.v_xc[0, 1]:.6f} Eh")


if __name__ == "__main__":
    main()
