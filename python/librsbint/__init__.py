"""librsbint: CPU-only real-space integration and IQA engine."""

from ._ffi import (
    LibRsbIntError,
    active_handles,
    build_summary,
    features,
    version,
)
from .basins import (
    BOOL_COMMON_REFINEMENT,
    BOOL_DIFFERENCE,
    BOOL_INTERSECTION,
    BOOL_UNION,
    IMPLICIT_CUBE,
    IMPLICIT_DUMBBELL,
    IMPLICIT_ELLIPSOID,
    IMPLICIT_HALFSPACE,
    IMPLICIT_SPHERE,
    IMPLICIT_TORUS,
    IMPLICIT_TWO_SPHERES,
    Partition,
)
from .elf import ELFResults, classify_elf_basins, integrate_elf
from .integrate import (
    Grid,
    basin_overlaps,
    compensated_sum,
    coulomb_matrix,
    direct_coulomb,
    integrate_1e,
)
from .io import (
    export_pyscf_casscf,
    export_pyscf_mp2,
    export_pyscf_state,
    extract_pyscf_casscf_data,
    extract_pyscf_data,
    extract_pyscf_mp2_data,
    read_state_hdf5,
    write_state_hdf5,
)
from .iqa import hf_exchange, libxc_version, run_iqa
from .model import ElectronicState, GaussianBasis, System
from .results import Results

__all__ = [
    "BOOL_COMMON_REFINEMENT",
    "BOOL_DIFFERENCE",
    "BOOL_INTERSECTION",
    "BOOL_UNION",
    "IMPLICIT_CUBE",
    "IMPLICIT_DUMBBELL",
    "IMPLICIT_ELLIPSOID",
    "IMPLICIT_HALFSPACE",
    "IMPLICIT_SPHERE",
    "IMPLICIT_TORUS",
    "IMPLICIT_TWO_SPHERES",
    "ELFResults",
    "ElectronicState",
    "GaussianBasis",
    "Grid",
    "LibRsbIntError",
    "Partition",
    "Results",
    "System",
    "active_handles",
    "basin_overlaps",
    "build_summary",
    "classify_elf_basins",
    "compensated_sum",
    "coulomb_matrix",
    "direct_coulomb",
    "export_pyscf_casscf",
    "export_pyscf_mp2",
    "export_pyscf_state",
    "extract_pyscf_casscf_data",
    "extract_pyscf_data",
    "extract_pyscf_mp2_data",
    "features",
    "hf_exchange",
    "integrate_1e",
    "integrate_elf",
    "libxc_version",
    "read_state_hdf5",
    "run_iqa",
    "version",
    "write_state_hdf5",
]
