"""M1 reference cross-validation against PySCF (AO values, gradients, Laplacians, rho, tau, ELF)."""

import numpy as np
import pytest
from pyscf import dft, gto, scf

import librsbint


@pytest.mark.parametrize(
    "atom,basis,spin,method,cart",
    [
        ("H 0 0 0", "6-31g", 1, "uhf", False),
        ("He 0 0 0", "def2-svp", 0, "rhf", False),
        ("H 0 0 -0.37; H 0 0 0.37", "6-31g", 0, "rhf", False),
        ("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "def2-svp", 0, "rhf", False),
        ("Li 0 0 0; H 0 0 1.6", "sto-3g", 0, "rhf", True),
    ],
)
def test_pyscf_pointwise_ao_and_density_fields(tmp_path, atom, basis, spin, method, cart):
    mol = gto.M(atom=atom, basis=basis, spin=spin, cart=cart, verbose=0)
    mf = scf.UHF(mol).run() if method == "uhf" else scf.RHF(mol).run()
    assert mf.converged

    h5 = tmp_path / "state.h5"
    librsbint.export_pyscf_state(mol, mf, h5)

    rng = np.random.default_rng(42)
    pts = rng.uniform(-1.5, 1.5, size=(12, 3))

    # PySCF reference AO values, gradients, Laplacians
    gto_tag = "GTOval_cart_deriv2" if cart else "GTOval_sph_deriv2"
    ao_ref = mol.eval_gto(
        gto_tag, pts
    )  # shape (10, npts, nao): val, gx, gy, gz, xx, xy, xz, yy, yz, zz
    val_ref = ao_ref[0]
    grad_ref = ao_ref[1:4]
    lap_ref = ao_ref[4] + ao_ref[7] + ao_ref[9]

    # PySCF reference density, grad rho, lap rho, positive tau
    dm = mf.make_rdm1()
    dm_tot = dm[0] + dm[1] if method == "uhf" else dm
    rho_ref = dft.numint.eval_rho(mol, ao_ref, dm_tot, xctype="MGGA")
    # PySCF MGGA rho layout: [rho, gx, gy, gz, lap, tau], tau = 0.5*sum D (grad chi).(grad chi)

    with (
        librsbint.GaussianBasis.from_hdf5(h5) as bas,
        librsbint.ElectronicState.from_hdf5(h5) as st,
    ):
        assert bas.nao == mol.nao
        ao_out = bas.eval_ao(pts, grad=True, lap=True)
        assert np.allclose(ao_out["val"], val_ref, rtol=1e-12, atol=1e-12)
        assert np.allclose(ao_out["grad"], grad_ref, rtol=1e-12, atol=1e-12)
        assert np.allclose(ao_out["lap"], lap_ref, rtol=1e-11, atol=1e-11)

        fld = st.eval_fields(bas, pts, grad=True, tau=True, lap=True, elf=True)
        assert np.allclose(fld["rho"], rho_ref[0], rtol=1e-12, atol=1e-12)
        assert np.allclose(fld["grad_rho"], rho_ref[1:4].T, rtol=1e-11, atol=1e-11)
        assert np.allclose(fld["lap_rho"], rho_ref[4], rtol=1e-11, atol=1e-11)
        assert np.allclose(fld["tau"], rho_ref[5], rtol=1e-11, atol=1e-11)
        assert np.all((fld["elf"] >= 0.0) & (fld["elf"] <= 1.0 + 1e-14))

        # Exact 1e (H) and 2e closed-shell (He, H2) single-orbital identity: ELF == 1.0
        if (
            atom.startswith("H 0 0 0")
            or atom.startswith("He 0 0 0")
            or atom.startswith("H 0 0 -0.37")
        ):
            assert np.allclose(fld["elf"], 1.0, atol=1e-12)
