"""Example: Ethylene (C2H4) ELF integration — C(C) cores, V(C,H) bonds & banana V(C,C) pi-bonds."""

from __future__ import annotations

import sys

import numpy as np
from pyscf import gto, scf

import librsbint as lr


def main() -> None:
    run_2e = "--iqa" in sys.argv
    # Planar ethylene in Bohr (C=C along z, molecular plane yz, pi-cloud along +/- x)
    mol = gto.M(
        atom=(
            "C 0 0 -1.26; C 0 0 1.26; "
            "H 0 1.75 -2.33; H 0 -1.75 -2.33; "
            "H 0 1.75 2.33; H 0 -1.75 2.33"
        ),
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()

    with lr.from_pyscf(mol, mf) as wf:
        elf = lr.integrate_elf(
            wf,
            ngrid_axis=13,
            atol=4e-3,
            max_depth=5,
            max_points=14000,
            rule_order=4,
            duffy_order=4,
            include_iqa=run_2e,
            eps_fmm=1e-6,
        )
        print("=== Ethylene C2H4 (RHF/STO-3G) ELF Basin Analysis ===")
        print(elf.summary_table())

        cc_idx = [i for i, t in enumerate(elf.synaptic_types) if t == "disynaptic"]
        if cc_idx:
            cc_pop = float(np.sum(elf.populations[cc_idx]))
            print(
                f"\nC=C double bond ({len(cc_idx)} disynaptic banana basins): "
                f"total population = {cc_pop:.4f} e"
            )
        if elf.iqa is not None:
            print(
                f"ELF HF-IQA (nuclear_policy='separate'): "
                f"E_tot={elf.iqa.totals['e_total_components']:.5f} Eh "
                f"(PySCF={mf.e_tot:.5f} Eh)"
            )


if __name__ == "__main__":
    main()
