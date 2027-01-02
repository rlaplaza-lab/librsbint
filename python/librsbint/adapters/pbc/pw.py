"""Plane-wave DFT readers (Quantum ESPRESSO .save & VASP WAVECAR), IBZ unfolding, and FFT."""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import ifftn

from ..._common import ANGSTROM_TO_BOHR, SYMBOL_TO_Z

EV_TO_HARTREE = 1.0 / 27.211386245988
RY_TO_HARTREE = 0.5
# VASP internal constant c = 2 m_e / hbar^2 in eV^-1 A^-2 (0.262465831)
_VASP_C_RY_ANG2 = 0.262465831


def _next_smooth_fft(n: int) -> int:
    """Return smallest >= n of the form 2^a 3^b 5^c for fast PocketFFT."""
    m = max(4, int(n))
    while True:
        x = m
        for p in (2, 3, 5):
            while x % p == 0:
                x //= p
        if x == 1:
            return m
        m += 1


def _wrap_k_frac(k: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    w = k - np.floor(k + tol)
    w[np.abs(w) < tol] = 0.0
    w[np.abs(w - 1.0) < tol] = 0.0
    return w


def unfold_ibz_to_full_bz(
    kpts_frac: np.ndarray,
    g_vecs_ibz: Sequence[np.ndarray],
    coeffs_ibz: Sequence[np.ndarray],
    occ_ibz: np.ndarray,
    *,
    k_weights_ibz: np.ndarray | None = None,
    sym_rotations: np.ndarray | None = None,
    sym_translations: np.ndarray | None = None,
    time_reversal: bool = True,
    lattice_bohr: np.ndarray | None = None,
    coords_frac: np.ndarray | None = None,
    atomic_numbers: np.ndarray | None = None,
    tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Unfold IBZ plane-wave Bloch states to the full Brillouin zone in exact G-space.

    For each space-group operation ``{R | tau}`` acting on fractional coordinates as
    ``x' = R x + tau``, reciprocal vectors transform by ``S = (R^{-1})^T``:
        ``k' = S k``,  ``G' = S G``,  ``c_{n,k'}(G') = exp(-2 pi i (k' + G') . tau) c_{n,k}(G)``.
    Time-reversal maps ``k -> -k``, ``G -> -G``, ``c -> conj(c)``.
    """
    k_in = np.asarray(kpts_frac, dtype=np.float64).reshape(-1, 3)
    nk_ibz = int(k_in.shape[0])

    rots: np.ndarray
    trans: np.ndarray
    if sym_rotations is not None:
        rots = np.asarray(sym_rotations, dtype=np.int32).reshape(-1, 3, 3)
        trans = (
            np.zeros((rots.shape[0], 3), dtype=np.float64)
            if sym_translations is None
            else np.asarray(sym_translations, dtype=np.float64).reshape(rots.shape[0], 3)
        )
    elif lattice_bohr is not None and coords_frac is not None and atomic_numbers is not None:
        try:
            import spglib

            sym = spglib.get_symmetry(
                (lattice_bohr.tolist(), coords_frac.tolist(), atomic_numbers.tolist())
            )
            if sym is not None:
                rots = np.asarray(sym["rotations"], dtype=np.int32)
                trans = np.asarray(sym["translations"], dtype=np.float64)
            else:
                rots = np.eye(3, dtype=np.int32)[None, :, :]
                trans = np.zeros((1, 3), dtype=np.float64)
        except ImportError:
            rots = np.eye(3, dtype=np.int32)[None, :, :]
            trans = np.zeros((1, 3), dtype=np.float64)
    else:
        rots = np.eye(3, dtype=np.int32)[None, :, :]
        trans = np.zeros((1, 3), dtype=np.float64)

    # Reciprocal-space integer rotation matrices S = round(inv(R)^T)
    s_mats = np.rint(np.linalg.inv(rots.astype(np.float64)).transpose(0, 2, 1)).astype(np.int32)

    out_k: list[np.ndarray] = []
    out_w: list[float] = []
    out_g: list[np.ndarray] = []
    out_c: list[np.ndarray] = []
    out_o: list[np.ndarray] = []
    w_ibz = (
        np.asarray(k_weights_ibz, dtype=np.float64).reshape(-1)
        if k_weights_ibz is not None
        else None
    )

    def _is_present(kw: np.ndarray) -> bool:
        for existing in out_k:
            d = kw - existing
            d -= np.round(d)
            if float(np.max(np.abs(d))) < tol:
                return True
        return False

    tr_signs = (1, -1) if time_reversal else (1,)
    for ik in range(nk_ibz):
        k0 = k_in[ik]
        g0 = np.asarray(g_vecs_ibz[ik], dtype=np.int32)
        c0 = np.asarray(coeffs_ibz[ik], dtype=np.complex128)
        o0 = np.asarray(occ_ibz[ik], dtype=np.float64)
        star_start = len(out_k)

        for tr in tr_signs:
            for s_mat, tau in zip(s_mats, trans, strict=True):
                k_rot = tr * (s_mat @ k0)
                k_wrap = _wrap_k_frac(k_rot, tol=tol)
                if _is_present(k_wrap):
                    continue
                g_shift = np.rint(k_rot - k_wrap).astype(np.int32)
                g_new = (tr * (g0 @ s_mat.T)) + g_shift[None, :]
                c_work = np.conj(c0) if tr < 0 else c0
                if np.any(np.abs(tau) > 1e-12):
                    kp_plus_g = k_wrap[None, :] + g_new.astype(np.float64)
                    phase = np.exp(-2.0j * np.pi * (kp_plus_g @ tau))
                    c_new = c_work * phase[None, :]
                else:
                    c_new = c_work.copy()
                out_k.append(k_wrap)
                out_g.append(np.ascontiguousarray(g_new, dtype=np.int32))
                out_c.append(np.ascontiguousarray(c_new, dtype=np.complex128))
                out_o.append(o0.copy())
        n_star = len(out_k) - star_start
        if n_star > 0:
            w_each = float(w_ibz[ik]) / float(n_star) if w_ibz is not None else 1.0
            out_w.extend([w_each] * n_star)

    k_full = np.ascontiguousarray(np.vstack(out_k), dtype=np.float64)
    w_arr = np.asarray(out_w, dtype=np.float64)
    w_full = np.ascontiguousarray(w_arr / np.sum(w_arr), dtype=np.float64)
    occ_full = np.ascontiguousarray(np.vstack(out_o), dtype=np.float64)
    return k_full, w_full, out_g, out_c, occ_full


def pw_to_realspace_grids(
    lattice_bohr: np.ndarray,
    kpts_frac: np.ndarray,
    k_weights: np.ndarray,
    g_vecs_k: Sequence[np.ndarray],
    coeffs_a_k: Sequence[np.ndarray],
    occ_a_k: np.ndarray,
    *,
    coeffs_b_k: Sequence[np.ndarray] | None = None,
    occ_b_k: np.ndarray | None = None,
    fft_shape: tuple[int, int, int] | None = None,
    bloch_shape: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Multi-threaded FFT synthesis of exact real-space ``rho``, spectral ``tau``, and ``u_nk(r)``.

    Input ``coeffs_a_k[ik]`` has shape ``(nband, npw_k)`` normalized so ``sum_G |c_G|^2 = 1``.
    """
    lat = np.ascontiguousarray(lattice_bohr, dtype=np.float64)
    vol = abs(float(np.linalg.det(lat)))
    # Reciprocal lattice rows b_i satisfy a_i . b_j = 2 pi delta_ij
    recip = 2.0 * np.pi * np.linalg.inv(lat).T

    k_frac = np.ascontiguousarray(kpts_frac, dtype=np.float64).reshape(-1, 3)
    k_cart = np.ascontiguousarray(k_frac @ recip, dtype=np.float64)
    kw = np.ascontiguousarray(k_weights, dtype=np.float64)
    kw = kw / np.sum(kw)
    nk = int(k_frac.shape[0])

    # Determine alias-free 2*G_max box for rho & tau, and 1*G_max box for u_nk
    g_max = np.zeros(3, dtype=np.int32)
    for g in g_vecs_k:
        if g.size > 0:
            g_max = np.maximum(g_max, np.max(np.abs(g), axis=0))

    f_shape: tuple[int, int, int] = (
        (
            _next_smooth_fft(max(12, int(4 * g_max[0] + 2))),
            _next_smooth_fft(max(12, int(4 * g_max[1] + 2))),
            _next_smooth_fft(max(12, int(4 * g_max[2] + 2))),
        )
        if fft_shape is None
        else fft_shape
    )
    b_shape: tuple[int, int, int] = (
        (
            _next_smooth_fft(max(12, int(2 * g_max[0] + 2))),
            _next_smooth_fft(max(12, int(2 * g_max[1] + 2))),
            _next_smooth_fft(max(12, int(2 * g_max[2] + 2))),
        )
        if bloch_shape is None
        else bloch_shape
    )

    nx, ny, nz = f_shape
    ux, uy, uz = b_shape
    n_fft = nx * ny * nz
    n_u = ux * uy * uz
    scale_fft = n_fft / np.sqrt(vol)
    scale_u = n_u / np.sqrt(vol)

    def _synth_spin(
        coeffs_k: Sequence[np.ndarray], occ_k: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rho = np.zeros((nx, ny, nz), dtype=np.float64)
        tau = np.zeros((nx, ny, nz), dtype=np.float64)
        occ_arr = np.asarray(occ_k, dtype=np.float64)
        occ_bands = np.flatnonzero(np.any(occ_arr > 1e-12, axis=0))
        if occ_bands.size == 0 and occ_arr.shape[1] > 0:
            occ_bands = np.array([0], dtype=np.int64)
        nband_occ = int(occ_bands.size)
        u_out = np.zeros((nk, nband_occ, ux, uy, uz), dtype=np.complex128)
        occ_out = np.ascontiguousarray(occ_arr[:, occ_bands], dtype=np.float64)

        for ik in range(nk):
            g = np.asarray(g_vecs_k[ik], dtype=np.int32)
            c = np.asarray(coeffs_k[ik], dtype=np.complex128)
            occ = occ_arr[ik]
            wk = float(kw[ik])

            ix_f, iy_f, iz_f = g[:, 0] % nx, g[:, 1] % ny, g[:, 2] % nz
            ix_u, iy_u, iz_u = g[:, 0] % ux, g[:, 1] % uy, g[:, 2] % uz
            k_plus_g = k_cart[ik][None, :] + g.astype(np.float64) @ recip  # (npw, 3)

            for out_b, ib in enumerate(occ_bands):
                if occ[ib] <= 1e-12:
                    continue
                cb = c[ib]
                buf_u = np.zeros((ux, uy, uz), dtype=np.complex128)
                buf_u[ix_u, iy_u, iz_u] = cb
                u_out[ik, out_b] = ifftn(buf_u, workers=-1) * scale_u

                # Alias-free fine grid for rho and exact spectral kinetic energy density tau
                buf_f = np.zeros((nx, ny, nz), dtype=np.complex128)
                buf_f[ix_f, iy_f, iz_f] = cb
                u_f = ifftn(buf_f, workers=-1) * scale_fft
                w_occ = wk * float(occ[ib])
                rho += w_occ * (u_f.real * u_f.real + u_f.imag * u_f.imag)

                grad_sq = np.zeros((nx, ny, nz), dtype=np.float64)
                for alpha in range(3):
                    buf_g = np.zeros((nx, ny, nz), dtype=np.complex128)
                    buf_g[ix_f, iy_f, iz_f] = (1.0j * k_plus_g[:, alpha]) * cb
                    du = ifftn(buf_g, workers=-1) * scale_fft
                    grad_sq += du.real * du.real + du.imag * du.imag
                tau += 0.5 * w_occ * grad_sq

        return rho, tau, u_out, occ_out

    rho_a, tau_a, u_a, occ_a_trim = _synth_spin(coeffs_a_k, np.asarray(occ_a_k, dtype=np.float64))
    is_restricted = coeffs_b_k is None or occ_b_k is None
    if is_restricted:
        rho_b, tau_b, u_b, occ_b_trim = rho_a.copy(), tau_a.copy(), None, None
    else:
        assert coeffs_b_k is not None and occ_b_k is not None
        rho_b, tau_b, u_b, occ_b_trim = _synth_spin(
            coeffs_b_k, np.asarray(occ_b_k, dtype=np.float64)
        )

    return {
        "kpts_cart": k_cart,
        "k_weights": kw,
        "rho_a": np.ascontiguousarray(rho_a, dtype=np.float64),
        "rho_b": np.ascontiguousarray(rho_b, dtype=np.float64),
        "tau_a": np.ascontiguousarray(tau_a, dtype=np.float64),
        "tau_b": np.ascontiguousarray(tau_b, dtype=np.float64),
        "occ_a": occ_a_trim,
        "occ_b": occ_b_trim,
        "u_a": np.ascontiguousarray(u_a, dtype=np.complex128),
        "u_b": None if u_b is None else np.ascontiguousarray(u_b, dtype=np.complex128),
        "is_restricted": is_restricted,
        "fft_shape": f_shape,
        "bloch_shape": b_shape,
    }


def _read_fortran_record(fh: Any) -> bytes:
    hdr = fh.read(4)
    if len(hdr) < 4:
        raise EOFError("Truncated Fortran unformatted record header")
    (nbytes,) = struct.unpack("<i", hdr)
    payload = fh.read(nbytes)
    if len(payload) < nbytes:
        raise EOFError("Truncated Fortran unformatted record payload")
    trl = fh.read(4)
    if len(trl) < 4 or struct.unpack("<i", trl)[0] != nbytes:
        raise ValueError("Corrupted Fortran unformatted record trailer")
    return payload


def _read_qe_wfc_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Read a single Quantum ESPRESSO ``wfc*.hdf5`` or Fortran unformatted ``wfc*.dat`` file.

    Returns ``(kpt_cart_bohr_inv, g_vecs_int, coeffs_nband_npw, gamma_only)``.
    """
    if path.suffix.lower() in (".hdf5", ".h5"):
        import h5py

        with h5py.File(path, "r") as f:
            gamma_only = bool(f.attrs.get("gamma_only", False))
            kpt = np.asarray(f.attrs["xk"], dtype=np.float64).reshape(3)
            mill = np.asarray(f["MillerIndices"][:], dtype=np.int32).reshape(-1, 3)
            evc_raw = np.asarray(f["evc"][:])
            if np.iscomplexobj(evc_raw):
                evc = np.ascontiguousarray(evc_raw, dtype=np.complex128)
            else:
                evc = np.ascontiguousarray(evc_raw.view(np.complex128))
            nbnd = int(f.attrs.get("nbnd", evc.shape[0]))
            igwx = int(f.attrs.get("igwx", mill.shape[0]))
            evc = evc.reshape(nbnd, igwx)
    else:
        with path.open("rb") as fh:
            # Record 1: ik, xk(3), ispin, gamma_only, scalef
            r1 = _read_fortran_record(fh)
            _, xk0, xk1, xk2, _, gamma_int, _ = struct.unpack("<i3diid", r1[:44])
            kpt = np.array([xk0, xk1, xk2], dtype=np.float64)
            gamma_only = bool(gamma_int)
            # Record 2: ngw, igwx, npol, nbnd
            r2 = _read_fortran_record(fh)
            _, igwx, npol, nbnd = struct.unpack("<4i", r2[:16])
            if npol != 1:
                raise NotImplementedError(
                    "Non-collinear spinor QE wavefunctions (npol=2) not yet supported"
                )
            # Record 3: b1(3), b2(3), b3(3)
            _ = _read_fortran_record(fh)
            # Record 4: Miller indices (3, igwx) in Fortran order -> (igwx, 3) C-order
            r4 = _read_fortran_record(fh)
            mill = np.frombuffer(r4, dtype="<i4").reshape(igwx, 3).copy()
            # Records 5..5+nbnd-1: evc(igwx) complex128 per band
            evc = np.empty((nbnd, igwx), dtype=np.complex128)
            for ib in range(nbnd):
                rb = _read_fortran_record(fh)
                evc[ib, :] = np.frombuffer(rb, dtype="<c16", count=igwx)

    if gamma_only:
        # Restore full G-sphere from half-G storage (skip G=0 duplication)
        nz_mask = np.any(mill != 0, axis=1)
        mill_full = np.vstack([mill, -mill[nz_mask]])
        evc_full = np.hstack([evc, np.conj(evc[:, nz_mask])])
        # Renormalize each band cleanly to sum |c|^2 = 1
        norms = np.linalg.norm(evc_full, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        evc_full = evc_full / norms
        return (
            kpt,
            np.ascontiguousarray(mill_full, dtype=np.int32),
            np.ascontiguousarray(evc_full),
            True,
        )

    return kpt, mill, evc, False


def _read_qe_charge_density(
    save_dir: Path, lattice_bohr: np.ndarray, fft_shape: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Read QE ``charge-density.hdf5`` or ``.dat`` into real-space ``(rho_a, rho_b)``."""
    h5_path = save_dir / "charge-density.hdf5"
    dat_path = save_dir / "charge-density.dat"
    nx, ny, nz = fft_shape
    vol = abs(float(np.linalg.det(lattice_bohr)))
    n_fft = nx * ny * nz

    if h5_path.exists():
        import h5py

        with h5py.File(h5_path, "r") as f:
            gamma_only = bool(f.attrs.get("gamma_only", False))
            mill = np.asarray(f["MillerIndices"][:], dtype=np.int32).reshape(-1, 3)
            rhotot_g = np.asarray(f["rhotot_g"][:]).view(np.complex128).ravel()
            rhodiff_g = (
                np.asarray(f["rhodiff_g"][:]).view(np.complex128).ravel()
                if "rhodiff_g" in f
                else None
            )
    elif dat_path.exists():
        with dat_path.open("rb") as fh:
            r1 = _read_fortran_record(fh)
            gamma_int, ngm_g, nspin = struct.unpack("<3i", r1[:12])
            gamma_only = bool(gamma_int)
            _ = _read_fortran_record(fh)  # b1, b2, b3
            r3 = _read_fortran_record(fh)
            mill = np.frombuffer(r3, dtype="<i4").reshape(ngm_g, 3).copy()
            r4 = _read_fortran_record(fh)
            rhotot_g = np.frombuffer(r4, dtype="<c16", count=ngm_g).copy()
            rhodiff_g = None
            if nspin == 2:
                r5 = _read_fortran_record(fh)
                rhodiff_g = np.frombuffer(r5, dtype="<c16", count=ngm_g).copy()
    else:
        raise FileNotFoundError(f"No charge-density.hdf5 or charge-density.dat in {save_dir}")

    def _g_to_r(cg: np.ndarray) -> np.ndarray:
        buf = np.zeros((nx, ny, nz), dtype=np.complex128)
        buf[mill[:, 0] % nx, mill[:, 1] % ny, mill[:, 2] % nz] = cg
        if gamma_only:
            nz_m = np.any(mill != 0, axis=1)
            mn = -mill[nz_m]
            buf[mn[:, 0] % nx, mn[:, 1] % ny, mn[:, 2] % nz] = np.conj(cg[nz_m])
        # QE rho(G) = (1/V) int rho(r) e^{-i G.r} dr => rho(r) = sum_G rho(G) e^{i G.r} = N*ifftn
        return np.ascontiguousarray(np.real(ifftn(buf, workers=-1)) * n_fft, dtype=np.float64)

    rho_tot = _g_to_r(rhotot_g)
    if rhodiff_g is not None:
        rho_diff = _g_to_r(rhodiff_g)
        rho_a = np.ascontiguousarray(0.5 * (rho_tot + rho_diff), dtype=np.float64)
        rho_b = np.ascontiguousarray(0.5 * (rho_tot - rho_diff), dtype=np.float64)
        is_res = False
    else:
        rho_a = np.ascontiguousarray(0.5 * rho_tot, dtype=np.float64)
        rho_b = rho_a.copy()
        is_res = True
    _ = vol
    return rho_a, rho_b, is_res


def read_qe_save(
    save_dir: str | Path,
    *,
    unfold: bool = True,
    load_wavefunctions: bool = True,
    fft_shape: tuple[int, int, int] | None = None,
    bloch_shape: tuple[int, int, int] | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
) -> dict[str, Any]:
    """Read a Quantum ESPRESSO ``prefix.save`` directory (XML + ``wfc*`` + ``charge-density``)."""
    sdir = Path(save_dir)
    xml_path = sdir / "data-file-schema.xml"
    if not xml_path.exists():
        raise FileNotFoundError(f"Missing Quantum ESPRESSO schema XML: {xml_path}")

    root = ET.parse(xml_path).getroot()
    out_el = root.find("output")
    if out_el is None:
        raise ValueError(f"{xml_path}: missing <output> element")

    # Atomic structure (QE XML stores Bohr!)
    as_el = out_el.find("atomic_structure")
    assert as_el is not None
    alat = float(as_el.attrib.get("alat", "1.0"))
    cell_el = as_el.find("cell")
    assert cell_el is not None
    lattice = np.array(
        [[float(x) for x in (cell_el.findtext(tag) or "").split()] for tag in ("a1", "a2", "a3")],
        dtype=np.float64,
    )
    recip = 2.0 * np.pi * np.linalg.inv(lattice).T

    # Valence charges per species (if present)
    sp_zval: dict[str, float] = {}
    sp_el = out_el.find("atomic_species")
    if sp_el is not None:
        for sp in sp_el.findall("species"):
            name = sp.attrib.get("name", "")
            zv = sp.findtext("valence_charge")
            if name and zv is not None:
                sp_zval[name] = float(zv)

    z_list: list[int] = []
    q_list: list[float] = []
    coords_list: list[list[float]] = []
    apos_el = as_el.find("atomic_positions")
    assert apos_el is not None
    for atom in apos_el.findall("atom"):
        sym = atom.attrib["name"]
        clean_sym = "".join(ch for ch in sym if ch.isalpha())
        z = SYMBOL_TO_Z.get(clean_sym.upper(), 1)
        z_list.append(z)
        q_list.append(sp_zval.get(sym, float(z)))
        coords_list.append([float(x) for x in (atom.text or "").split()[:3]])

    z_int = np.asarray(z_list, dtype=np.int32)
    z_chg = np.asarray(q_list, dtype=np.float64)
    coords = np.ascontiguousarray(coords_list, dtype=np.float64)

    # Band structure, k-points, spin, occupations
    bs_el = out_el.find("band_structure")
    assert bs_el is not None
    lsda = (bs_el.findtext("lsda") or "false").strip().lower() == "true"
    nelec = float(bs_el.findtext("nelec") or np.sum(z_chg))

    kpts_cart_list: list[np.ndarray] = []
    kw_list: list[float] = []
    occ_a_list: list[np.ndarray] = []
    occ_b_list: list[np.ndarray] = []

    tpiba = 2.0 * np.pi / alat
    for ks in bs_el.findall("ks_energies"):
        kp_el = ks.find("k_point")
        assert kp_el is not None
        kw_list.append(float(kp_el.attrib.get("weight", "1.0")))
        kpts_cart_list.append(np.array([float(x) for x in (kp_el.text or "").split()[:3]]) * tpiba)
        occ_vals = np.array([float(x) for x in (ks.findtext("occupations") or "").split()])
        if lsda:
            half = occ_vals.size // 2
            occ_a_list.append(occ_vals[:half])
            occ_b_list.append(occ_vals[half:])
        else:
            # QE XML stores occupation in [0, 1] per spin or [0, 2]; normalize to per-spin [0, 1]
            occ_spin = 0.5 * occ_vals if np.max(occ_vals) > 1.05 else occ_vals
            occ_a_list.append(occ_spin)

    kpts_cart_ibz = np.ascontiguousarray(kpts_cart_list, dtype=np.float64)
    kpts_frac_ibz = np.ascontiguousarray(kpts_cart_ibz @ np.linalg.inv(recip), dtype=np.float64)
    kw_ibz = np.ascontiguousarray(kw_list, dtype=np.float64)
    kw_ibz /= np.sum(kw_ibz)
    occ_a_ibz = np.ascontiguousarray(occ_a_list, dtype=np.float64)
    occ_b_ibz = np.ascontiguousarray(occ_b_list, dtype=np.float64) if lsda else None

    # Symmetries from QE XML
    sym_rots: list[np.ndarray] = []
    sym_trans: list[np.ndarray] = []
    syms_el = out_el.find("symmetries")
    if syms_el is not None:
        for sym_el in syms_el.findall("symmetry"):
            rot_txt = sym_el.findtext("rotation")
            if rot_txt is not None:
                rmat = np.rint(np.fromstring(rot_txt, sep=" ").reshape(3, 3)).astype(np.int32)
                t_txt = sym_el.findtext("fractional_translation")
                tvec = np.fromstring(t_txt, sep=" ") if t_txt is not None else np.zeros(3)
                sym_rots.append(rmat)
                sym_trans.append(tvec)

    # Basis FFT grid metadata
    bg_el = out_el.find("basis_set/fft_grid")
    xml_fft = (
        (int(bg_el.attrib["nr1"]), int(bg_el.attrib["nr2"]), int(bg_el.attrib["nr3"]))
        if bg_el is not None
        else None
    )

    e_tot_el = out_el.findtext("total_energy/etot")
    e_tot = float(e_tot_el) if e_tot_el is not None else float("nan")
    xc_func = (out_el.findtext("dft/functional") or "").strip()

    # Check if wavefunction files exist
    def _find_wfc(prefix: str, ik: int) -> Path | None:
        for ext in (".hdf5", ".dat"):
            p = sdir / f"{prefix}{ik}{ext}"
            if p.exists():
                return p
        return None

    nk_ibz = int(kpts_frac_ibz.shape[0])
    has_wfc = load_wavefunctions and (
        (_find_wfc("wfcup", 1) if lsda else _find_wfc("wfc", 1)) is not None
    )

    if has_wfc:
        g_ibz: list[np.ndarray] = []
        ca_ibz: list[np.ndarray] = []
        cb_ibz: list[np.ndarray] = []
        for ik in range(1, nk_ibz + 1):
            pa = _find_wfc("wfcup" if lsda else "wfc", ik)
            assert pa is not None
            _, gm, evc_a, _ = _read_qe_wfc_file(pa)
            g_ibz.append(gm)
            ca_ibz.append(evc_a)
            if lsda:
                pb = _find_wfc("wfcdw", ik)
                assert pb is not None
                _, _, evc_b, _ = _read_qe_wfc_file(pb)
                cb_ibz.append(evc_b)

        if unfold and nk_ibz > 0 and (len(sym_rots) > 1 or nk_ibz > 1):
            rots_arr = np.asarray(sym_rots, dtype=np.int32) if sym_rots else None
            trans_arr = np.asarray(sym_trans, dtype=np.float64) if sym_trans else None
            k_f, kw_f, g_f, ca_f, oa_f = unfold_ibz_to_full_bz(
                kpts_frac_ibz,
                g_ibz,
                ca_ibz,
                occ_a_ibz,
                sym_rotations=rots_arr,
                sym_translations=trans_arr,
                time_reversal=True,
            )
            if lsda and occ_b_ibz is not None:
                _, _, _, cb_f, ob_f = unfold_ibz_to_full_bz(
                    kpts_frac_ibz,
                    g_ibz,
                    cb_ibz,
                    occ_b_ibz,
                    sym_rotations=rots_arr,
                    sym_translations=trans_arr,
                    time_reversal=True,
                )
            else:
                cb_f, ob_f = None, None
        else:
            k_f, kw_f, g_f, ca_f, oa_f = kpts_frac_ibz, kw_ibz, g_ibz, ca_ibz, occ_a_ibz
            cb_f = cb_ibz if lsda else None
            ob_f = occ_b_ibz if lsda else None

        grid_dict = pw_to_realspace_grids(
            lattice,
            k_f,
            kw_f,
            g_f,
            ca_f,
            oa_f,
            coeffs_b_k=cb_f,
            occ_b_k=ob_f,
            fft_shape=fft_shape or xml_fft,
            bloch_shape=bloch_shape,
        )
        grid_dict["source_format"] = "qe_save"
        vol = abs(float(np.linalg.det(lattice)))
        n_alpha = float(np.sum(grid_dict["rho_a"]) * vol / grid_dict["rho_a"].size)
        n_beta = float(np.sum(grid_dict["rho_b"]) * vol / grid_dict["rho_b"].size)
        is_restricted = bool(grid_dict["is_restricted"])
    else:
        shape_use = fft_shape or xml_fft
        if shape_use is None:
            raise ValueError(
                "Cannot determine FFT grid shape from QE XML; pass fft_shape=(nx,ny,nz)"
            )
        rho_a, rho_b, is_restricted = _read_qe_charge_density(sdir, lattice, shape_use)
        vol = abs(float(np.linalg.det(lattice)))
        n_alpha = float(np.sum(rho_a) * vol / rho_a.size)
        n_beta = float(np.sum(rho_b) * vol / rho_b.size)
        grid_dict = {
            "rho_a": rho_a,
            "rho_b": rho_b,
            "is_restricted": is_restricted,
            "source_format": "qe_charge",
        }

    return {
        "system": {
            "atomic_numbers": z_int,
            "nuclear_charges": z_chg,
            "coords_bohr": coords,
            "lattice_bohr": lattice,
            "pbc": (bool(pbc[0]), bool(pbc[1]), bool(pbc[2])),
            "net_charge": float(np.sum(z_chg)) - nelec,
            "spin_mult": max(1, round(abs(n_alpha - n_beta)) + 1),
            "nuclear_repulsion": 0.0,
            "method": "qe",
            "reference_e_total": e_tot,
        },
        "grid": grid_dict,
        "electronic": {
            "n_alpha": n_alpha,
            "n_beta": n_beta,
            "is_restricted": is_restricted,
            "is_complex": has_wfc,
            "method": "qe",
            "functional_id": xc_func,
        },
        "metadata": {
            "source_format": "qe_save",
            "has_wavefunctions": has_wfc,
            "nk_ibz": nk_ibz,
            "functional": xc_func,
        },
    }


def _vasp_gsphere_for_k(
    k_frac: np.ndarray,
    recip_ang_inv: np.ndarray,
    encut_ev: float,
    nbmax: tuple[int, int, int],
    nplw_expected: int,
) -> tuple[np.ndarray, bool]:
    """Reconstruct VASP's exact G-vector ordering (igz outer, igy middle, igx inner).

    Automatically detects full G-sphere vs Gamma-only half-sphere (x or z convention) by matching
    ``nplw_expected`` from the WAVECAR header.
    """
    nb1, nb2, nb3 = nbmax
    gx_1d = np.arange(-nb1, nb1 + 1, dtype=np.int32)
    gy_1d = np.arange(-nb2, nb2 + 1, dtype=np.int32)
    gz_1d = np.arange(-nb3, nb3 + 1, dtype=np.int32)
    # VASP order: igz slowest, igy middle, igx fastest -> wrap 0..nb, -nb..-1
    gx_ord = np.concatenate([gx_1d[nb1:], gx_1d[:nb1]])
    gy_ord = np.concatenate([gy_1d[nb2:], gy_1d[:nb2]])
    gz_ord = np.concatenate([gz_1d[nb3:], gz_1d[:nb3]])

    zz, yy, xx = np.meshgrid(gz_ord, gy_ord, gx_ord, indexing="ij")
    g_all = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    kpg_cart = (k_frac[None, :] + g_all.astype(np.float64)) @ recip_ang_inv
    ekin_ev = np.sum(kpg_cart * kpg_cart, axis=1) / _VASP_C_RY_ANG2
    in_sphere = ekin_ev < encut_ev

    g_full = g_all[in_sphere]
    if g_full.shape[0] == nplw_expected:
        return np.ascontiguousarray(g_full, dtype=np.int32), False

    # Try Gamma-only half-sphere (x-half and z-half conventions)
    for half_mask in (
        (g_full[:, 0] > 0)
        | ((g_full[:, 0] == 0) & (g_full[:, 1] > 0))
        | ((g_full[:, 0] == 0) & (g_full[:, 1] == 0) & (g_full[:, 2] >= 0)),
        (g_full[:, 2] > 0)
        | ((g_full[:, 2] == 0) & (g_full[:, 1] > 0))
        | ((g_full[:, 2] == 0) & (g_full[:, 1] == 0) & (g_full[:, 0] >= 0)),
    ):
        g_half = g_full[half_mask]
        if g_half.shape[0] == nplw_expected:
            return np.ascontiguousarray(g_half, dtype=np.int32), True

    raise ValueError(
        f"WAVECAR G-sphere mismatch: expected nplw={nplw_expected}, "
        f"full sphere has {g_full.shape[0]} plane waves (check encut/lattice)"
    )


def _read_poscar_minimal(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read atomic numbers, coords_bohr, and lattice_bohr from a POSCAR/CONTCAR file."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    scale = float(lines[1].split()[0])
    lat_ang = np.array(
        [[float(x) for x in lines[2 + r].split()[:3]] for r in range(3)], dtype=np.float64
    )
    if scale < 0.0:
        lat_ang *= (abs(scale) / abs(float(np.linalg.det(lat_ang)))) ** (1.0 / 3.0)
    else:
        lat_ang *= scale
    lat_bohr = np.ascontiguousarray(lat_ang * ANGSTROM_TO_BOHR, dtype=np.float64)

    idx = 5
    toks = lines[idx].split()
    try:
        counts = [int(t) for t in toks]
        spec_z = list(range(1, len(counts) + 1))
    except ValueError:
        spec_z = [SYMBOL_TO_Z[t.upper()] for t in toks]
        idx += 1
        counts = [int(t) for t in lines[idx].split()]
    z_int = np.array(
        [z for z, n in zip(spec_z, counts, strict=True) for _ in range(n)], dtype=np.int32
    )
    idx += 1
    if lines[idx].strip().lower().startswith("s"):
        idx += 1
    is_direct = lines[idx].strip().lower().startswith("d")
    idx += 1
    raw_c = np.array(
        [[float(x) for x in lines[idx + a].split()[:3]] for a in range(z_int.size)],
        dtype=np.float64,
    )
    coords = (
        raw_c @ lat_bohr if is_direct else raw_c * (scale if scale > 0 else 1.0) * ANGSTROM_TO_BOHR
    )
    return z_int, np.ascontiguousarray(coords, dtype=np.float64), lat_bohr


def read_vasp_wavecar(
    path: str | Path,
    *,
    poscar: str | Path | None = None,
    unfold: bool = False,
    fft_shape: tuple[int, int, int] | None = None,
    bloch_shape: tuple[int, int, int] | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
) -> dict[str, Any]:
    """Read a VASP binary ``WAVECAR`` (rtag 45200/45210, ISPIN=1,2) into real-space grids."""
    src = Path(path)
    with src.open("rb") as fh:
        rec1 = np.fromfile(fh, dtype="<f8", count=3)
        recl = round(float(rec1[0]))
        ispin = round(float(rec1[1]))
        rtag = round(float(rec1[2]))
        cdtype: np.dtype[Any]
        if rtag == 45200:
            cdtype = np.dtype("<c8")
        elif rtag == 45210:
            cdtype = np.dtype("<c16")
        else:
            raise ValueError(
                f"{src.name}: unsupported VASP WAVECAR rtag={rtag} (expected 45200 or 45210)"
            )

        fh.seek(recl)
        rec2 = np.fromfile(fh, dtype="<f8", count=12)
        nk = round(float(rec2[0]))
        nband = round(float(rec2[1]))
        encut_ev = float(rec2[2])
        lat_ang = np.ascontiguousarray(rec2[3:12].reshape(3, 3), dtype=np.float64)
        lat_bohr = np.ascontiguousarray(lat_ang * ANGSTROM_TO_BOHR, dtype=np.float64)
        recip_ang_inv = 2.0 * np.pi * np.linalg.inv(lat_ang).T

        # Maximal G-index box along each axis
        g_max_f = np.sqrt(encut_ev * _VASP_C_RY_ANG2) / (2.0 * np.pi)
        nbmax = (
            int(np.ceil(g_max_f * float(np.linalg.norm(lat_ang[0])))) + 1,
            int(np.ceil(g_max_f * float(np.linalg.norm(lat_ang[1])))) + 1,
            int(np.ceil(g_max_f * float(np.linalg.norm(lat_ang[2])))) + 1,
        )

        kpts_frac = np.zeros((nk, 3), dtype=np.float64)
        g_vecs_k: list[np.ndarray] = []
        coeffs_spin: list[list[np.ndarray]] = [[] for _ in range(ispin)]
        occ_spin = np.zeros((ispin, nk, nband), dtype=np.float64)

        irec = 2
        for isp in range(ispin):
            for ik in range(nk):
                fh.seek(irec * recl)
                khdr = np.fromfile(fh, dtype="<f8", count=4 + 3 * nband)
                nplw = round(float(khdr[0]))
                k_f = khdr[1:4].copy()
                if isp == 0:
                    kpts_frac[ik] = k_f
                # khdr[4:] stores (e_re, e_im, occ) per band
                occ_spin[isp, ik, :] = khdr[6 : 4 + 3 * nband : 3]

                g_k, is_gamma_half = _vasp_gsphere_for_k(k_f, recip_ang_inv, encut_ev, nbmax, nplw)
                irec += 1

                c_k = np.empty((nband, nplw), dtype=np.complex128)
                for ib in range(nband):
                    fh.seek(irec * recl)
                    c_k[ib, :] = np.fromfile(fh, dtype=cdtype, count=nplw).astype(np.complex128)
                    irec += 1

                if is_gamma_half:
                    nz_m = np.any(g_k != 0, axis=1)
                    g_full = np.vstack([g_k, -g_k[nz_m]])
                    c_full = np.hstack([c_k, np.conj(c_k[:, nz_m])])
                else:
                    g_full = g_k
                    c_full = c_k

                norms = np.linalg.norm(c_full, axis=1, keepdims=True)
                norms[norms == 0.0] = 1.0
                c_full = c_full / norms
                if isp == 0:
                    g_vecs_k.append(g_full)
                coeffs_spin[isp].append(c_full)

    # Atomic structure from POSCAR/CONTCAR if provided (else fallback dummy atom at origin)
    poscar_path = Path(poscar) if poscar is not None else (src.parent / "POSCAR")
    if poscar_path.exists():
        z_int, coords, _ = _read_poscar_minimal(poscar_path)
    else:
        z_int = np.array([1], dtype=np.int32)
        coords = np.zeros((1, 3), dtype=np.float64)
    z_chg = z_int.astype(np.float64)

    occ_a = occ_spin[0]
    occ_b = occ_spin[1] if ispin == 2 else None
    ca_k = coeffs_spin[0]
    cb_k = coeffs_spin[1] if ispin == 2 else None
    kw = np.full(nk, 1.0 / nk, dtype=np.float64)

    if unfold:
        coords_frac = coords @ np.linalg.inv(lat_bohr)
        kpts_ibz_orig = kpts_frac.copy()
        g_ibz_orig = list(g_vecs_k)
        kpts_frac, kw, g_vecs_k, ca_k, occ_a = unfold_ibz_to_full_bz(
            kpts_ibz_orig,
            g_ibz_orig,
            ca_k,
            occ_a,
            lattice_bohr=lat_bohr,
            coords_frac=coords_frac,
            atomic_numbers=z_int,
        )
        if cb_k is not None and occ_b is not None:
            _, _, _, cb_k, occ_b = unfold_ibz_to_full_bz(
                kpts_ibz_orig,
                g_ibz_orig,
                cb_k,
                occ_b,
                lattice_bohr=lat_bohr,
                coords_frac=coords_frac,
                atomic_numbers=z_int,
            )

    grid_dict = pw_to_realspace_grids(
        lat_bohr,
        kpts_frac,
        kw,
        g_vecs_k,
        ca_k,
        occ_a,
        coeffs_b_k=cb_k,
        occ_b_k=occ_b,
        fft_shape=fft_shape,
        bloch_shape=bloch_shape,
    )
    grid_dict["source_format"] = "vasp_wavecar"
    vol = abs(float(np.linalg.det(lat_bohr)))
    n_alpha = float(np.sum(grid_dict["rho_a"]) * vol / grid_dict["rho_a"].size)
    n_beta = float(np.sum(grid_dict["rho_b"]) * vol / grid_dict["rho_b"].size)

    return {
        "system": {
            "atomic_numbers": z_int,
            "nuclear_charges": z_chg,
            "coords_bohr": coords,
            "lattice_bohr": lat_bohr,
            "pbc": (bool(pbc[0]), bool(pbc[1]), bool(pbc[2])),
            "net_charge": float(np.sum(z_chg)) - (n_alpha + n_beta),
            "spin_mult": max(1, round(abs(n_alpha - n_beta)) + 1),
            "nuclear_repulsion": 0.0,
            "method": "vasp_wavecar",
        },
        "grid": grid_dict,
        "electronic": {
            "n_alpha": n_alpha,
            "n_beta": n_beta,
            "is_restricted": ispin == 1,
            "is_complex": True,
            "method": "vasp_wavecar",
        },
        "metadata": {
            "source_format": "vasp_wavecar",
            "rtag": rtag,
            "ispin": ispin,
            "nk": nk,
            "nband": nband,
            "encut_ev": encut_ev,
        },
    }
