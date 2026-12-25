"""Two-stage partition inspection and targeted fragment IQA example (AIM and ELF).

Demonstrates:
  1. Inspecting AIM basins (including fast 1e populations) before 2e IQA, grouping atoms
     into named fragments upfront, querying pairwise interactions, and comparing against
     post-hoc ``Results.group(...)``.
  2. Inspecting non-atomic ELF basins (core, bond, lone-pair) where atoms do not match
     basins 1:1, and targeting monosynaptic lone-pair basins with ``unmapped="rest"``.
"""

from __future__ import annotations

from pyscf import gto, scf

import librsbint as lr


def main() -> None:
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    backend = "fmm" if lr.features()["fmm3d"] else "direct"

    with lr.from_pyscf(mol, mf) as wf:
        # 1. AIM: inspect basins -> upfront named fragment IQA -> post-hoc verification
        with (
            wf.partition("aim", ngrid_axis=9) as aim_part,
            wf.grid(aim_part, atol=2e-3, max_depth=4, max_points=10000, rule_order=3) as grid,
        ):
            aim_report = aim_part.describe(wf, grid=grid)
            print("=== Stage 1: AIM Partition Inspection ===")
            print(aim_report.summary_table())

            groups = aim_report.group_by_atoms({"O_atom": [0], "H_pair": [1, 2]})
            res_frag = wf.run_iqa(
                aim_part,
                grid=grid,
                method="hf",
                backend=backend,
                basin_groups=groups,
            )
            print("\n=== Stage 2: Upfront Fragment HF-IQA ===")
            print(res_frag.summary_table())
            print(res_frag.interaction_table())
            print("O_atom -- H_pair:", res_frag.interaction("O_atom", "H_pair"))

            # Compare with post-hoc grouping from full atomic IQA
            res_atom = wf.run_iqa(aim_part, grid=grid, method="hf", backend=backend)
            res_post = res_atom.group({"O_atom": ["O1"]}, unmapped="rest", rest_label="H_pair")
            diff = abs(
                res_frag.interaction("O_atom", "H_pair")["e_inter"]
                - res_post.interaction("O_atom", "H_pair")["e_inter"]
            )
            print(f"Upfront vs post-hoc E_inter diff: {diff:.2e} Eh")

        # 2. ELF: non-atomic core / bond / lone-pair basins -> target lone pairs vs rest
        with (
            wf.partition("elf", ngrid_axis=11) as elf_part,
            wf.grid(elf_part, atol=3e-3, max_depth=4, max_points=10000, rule_order=3) as elf_grid,
        ):
            elf_report = elf_part.describe(wf, grid=elf_grid)
            print("\n=== ELF Partition Inspection (Non-Atomic Basins) ===")
            print(elf_report.summary_table())

            lone_pairs = elf_report.select(category="monosynaptic")
            elf_groups = elf_report.make_groups({"LonePairs": lone_pairs}, unmapped="rest")
            res_elf = wf.run_iqa(
                elf_part,
                grid=elf_grid,
                method="hf",
                backend=backend,
                basin_groups=elf_groups,
                nuclear_policy="separate",
            )
            print("\n=== Targeted ELF HF-IQA (LonePairs vs rest) ===")
            print(res_elf.summary_table())
            print("LonePairs -- rest:", res_elf.interaction("LonePairs", "rest"))


if __name__ == "__main__":
    main()
