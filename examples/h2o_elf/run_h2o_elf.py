"""Example: ELF basin integration, Silvi variance analysis, and QTAIM∩ELF bond polarity on H2O."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from pyscf import gto, scf

import librsbint as lr


def main() -> None:
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="6-31g",
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()

    with tempfile.TemporaryDirectory() as td:
        h5 = Path(td) / "h2o_hf.h5"
        lr.export_pyscf_state(mol, mf, h5)
        with (
            lr.System.from_hdf5(h5) as sys_obj,
            lr.GaussianBasis.from_hdf5(h5) as bas_obj,
            lr.ElectronicState.from_hdf5(h5) as st_obj,
        ):
            backend = "fmm" if lr.features()["fmm3d"] else "direct"
            elf = lr.integrate_elf(
                sys_obj,
                bas_obj,
                st_obj,
                ngrid_axis=13,
                atol=3e-3,
                max_depth=6,
                max_points=18000,
                rule_order=4,
                duffy_order=4,
                include_iqa=True,
                iqa_backend=backend,
                eps_fmm=1e-6,
                include_qtaim_intersection=True,
            )
            print("=== H2O (RHF/6-31G) ELF Basin Analysis ===")
            print(elf.summary_table())

            print("\nInter-basin Covariance Matrix cov(A, B):")
            cov = elf.covariance_matrix
            header = " " * 14 + "".join(f"{lbl:>12}" for lbl in elf.labels)
            print(header)
            for lbl, row in zip(elf.labels, cov, strict=False):
                print(f"{lbl:<14}" + "".join(f"{val:>12.4f}" for val in row))

            if elf.iqa is not None:
                print(
                    f"\nELF HF-IQA (nuclear_policy='separate'): "
                    f"E_H={elf.iqa.totals['e_hartree']:.5f} Eh, "
                    f"E_x={elf.iqa.totals['e_exchange']:.5f} Eh, "
                    f"E_tot={elf.iqa.totals['e_total_components']:.5f} Eh "
                    f"(PySCF={mf.e_tot:.5f} Eh)"
                )

            if elf.qtaim_elf_populations:
                print("\nQTAIM ∩ ELF Atomic Contributions (Raub-Jansen bond polarity):")
                for lbl, shares in sorted(elf.qtaim_elf_populations.items()):
                    tot = sum(shares.values())
                    parts = ", ".join(
                        f"QTAIM#{qid}={pop:.3f} ({100.0 * pop / max(tot, 1e-12):.1f}%)"
                        for qid, pop in sorted(shares.items())
                        if pop > 0.01
                    )
                    print(f"  {lbl:<14} (sum={tot:.3f} e): {parts}")

            assert abs(float(np.sum(elf.populations)) - mol.nelectron) < 5e-2


if __name__ == "__main__":
    main()
