import numpy as np
from scipy.constants import c, epsilon_0

from NLSE import CNLSE, CNLSE_1d, NLSE, NLSE_1d


def _bright_soliton_1d(x: np.ndarray, z: float, k: float, g: float, w0: float) -> np.ndarray:
    """Exact 1D focusing NLSE fundamental bright soliton with peak intensity A0^2."""
    # Equation in NLSE: i dpsi/dz = -(1/(2k)) d2psi/dx2 - g |psi|^2 psi
    # Note in kernels_cpu.py: arg = 1j * g * |psi|^2 where g = (k/2)*n2*c*eps0.
    # For n2 > 0 (focusing, g > 0): i dpsi/dz = -(1/(2k)) psi_xx - g |psi|^2 psi.
    # With g * A0^2 = 1 / (k * w0^2), psi(x, z) = A0 * sech(x / w0) * exp(i * z / (2 * k * w0^2)).
    a0 = np.sqrt(1.0 / (k * g * w0**2))
    phase = 0.5 * z / (k * w0**2)
    return (a0 / np.cosh(x / w0) * np.exp(1j * phase)).astype(np.complex128)


def test_double_precision_propagator_dtypes() -> None:
    """Ensure NLSE and CNLSE respect float64 grids and complex128 propagators when requested."""
    window = 4e-3
    sim_2d = NLSE(0.0, 1.0, window, 1e-10, None, 1e-3, NX=64, NY=64, backend="CPU")
    assert sim_2d.X.dtype == np.float64
    assert sim_2d.Y.dtype == np.float64
    assert sim_2d._build_propagator().dtype == np.complex64
    assert sim_2d._build_propagator(dtype=np.complex128).dtype == np.complex128

    sim_c = CNLSE(
        0.0, 1.0, window, 1e-10, 1e-10, None, 1e-3, NX=64, NY=64, backend="CPU"
    )
    sim_c.k2 = 2 * np.pi / 795e-9
    prop_default = sim_c._build_propagator()
    assert prop_default[0].dtype == np.complex64
    assert prop_default[1].dtype == np.complex64

    prop_128 = sim_c._build_propagator(dtype=np.complex128)
    assert prop_128[0].dtype == np.complex128
    assert prop_128[1].dtype == np.complex128, (
        "Component 2 propagator must preserve complex128 precision."
    )
    expected_2 = np.exp(
        -1j * 0.5 * (sim_c.Kxx**2 + sim_c.Kyy**2) / sim_c.k2 * sim_c.delta_z
    )
    assert np.max(np.abs(prop_128[1] - expected_2)) < 1e-15


def test_cnlse_2d_component2_double_precision_dispersion() -> None:
    """Verify component 2 achieves near machine-precision accuracy on free propagation in complex128."""
    window = 4e-3
    NX = 64
    L = 2e-2
    sim = CNLSE(0.0, 1.0, window, 1e-10, 1e-10, None, L, NX=NX, NY=NX, backend="CPU")
    sim.n2 = 0.0
    sim.n22 = 0.0
    sim.n12 = 0.0
    sim.k2 = 2 * np.pi / 795e-9
    sim.delta_z = L / 10

    w0 = 3.5e-4
    E0_c = np.exp(-(sim.XX**2 + sim.YY**2) / w0**2).astype(np.complex128)
    E0 = np.stack([E0_c, E0_c])

    out = sim.out_field(E0, L, precision="double", verbose=False, plot=False, normalize=False)
    assert sim.propagator.dtype == np.complex128

    # Exact linear propagation over L = 10 * delta_z
    exact_1 = np.fft.ifft2(
        np.fft.fft2(E0[0]) * np.exp(-1j * 0.5 * (sim.Kxx**2 + sim.Kyy**2) / sim.k * L)
    )
    exact_2 = np.fft.ifft2(
        np.fft.fft2(E0[1]) * np.exp(-1j * 0.5 * (sim.Kxx**2 + sim.Kyy**2) / sim.k2 * L)
    )
    err_1 = np.linalg.norm(out[0] - exact_1) / np.linalg.norm(exact_1)
    err_2 = np.linalg.norm(out[1] - exact_2) / np.linalg.norm(exact_2)
    assert err_1 < 1e-12
    assert err_2 < 1e-12


def test_first_run_fftw_preserves_input_field() -> None:
    """Ensure first-time FFTW_MEASURE planning does not overwrite the prepared input field A."""
    import pyfftw

    pyfftw.forget_wisdom()
    sim = NLSE_1d(0.0, 1.0, 1.0e-2, 1e-10, None, 0.125, NX=192, backend="CPU")
    sim.n2 = 0.0
    sim.delta_z = 0.125
    E0 = np.exp(-((sim.X / 4e-4) ** 2)).astype(np.complex128)
    out = sim.out_field(E0, 0.125, precision="double", verbose=False, plot=False, normalize=False)
    assert np.isclose(np.linalg.norm(out), np.linalg.norm(E0), rtol=1e-12)


def test_nlse_1d_yoshida_fourth_order_soliton() -> None:
    """Verify O(dz^4) Yoshida convergence and machine-precision L2 conservation on 1D bright soliton."""
    NX = 512
    window = 1.2e-2
    n2 = 1e-9
    L = 0.25
    w0 = 2.0e-4
    sim = NLSE_1d(0.0, 1.0, window, n2, None, L, NX=NX, backend="CPU")
    g_nl = 0.5 * sim.k * sim.n2 * c * epsilon_0
    psi_0 = _bright_soliton_1d(sim.X, 0.0, sim.k, g_nl, w0)
    psi_exact = _bright_soliton_1d(sim.X, L, sim.k, g_nl, w0)
    norm_0 = np.sum(np.abs(psi_0) ** 2)

    errs_2 = []
    errs_4 = []
    n_steps_list = [8, 16, 32]
    for n_steps in n_steps_list:
        sim.delta_z = L / n_steps
        sim.propagator = None
        out_2 = sim.out_field(psi_0, L, precision="double", verbose=False, plot=False, normalize=False)
        sim.propagator = None
        out_4 = sim.out_field(psi_0, L, precision="fourth", verbose=False, plot=False, normalize=False)
        errs_2.append(np.linalg.norm(out_2 - psi_exact) / np.linalg.norm(psi_exact))
        errs_4.append(np.linalg.norm(out_4 - psi_exact) / np.linalg.norm(psi_exact))
        norm_err = abs(np.sum(np.abs(out_4) ** 2) - norm_0) / norm_0
        assert norm_err < 1e-13

    order_2 = np.log2(errs_2[0] / errs_2[1])
    order_4 = np.log2(errs_4[0] / errs_4[1])
    assert 1.9 < order_2 < 2.15, f"Expected ~2nd order Strang, got {order_2:.3f}"
    assert 3.8 < order_4 < 4.2, f"Expected ~4th order Yoshida, got {order_4:.3f}"
    assert errs_4[-1] < 5e-7


def test_cnlse_1d_yoshida_manakov_soliton() -> None:
    """Verify O(dz^4) convergence on coupled 2-component Manakov vector soliton."""
    NX = 512
    window = 1.2e-2
    n2 = 1e-9
    n12 = 1e-9
    L = 0.25
    w0 = 2.0e-4
    sim = CNLSE_1d(0.0, 1.0, window, n2, n12, None, L, NX=NX, backend="CPU")
    # With k1=k2, n2=n22=n12=n2: Manakov vector soliton (cos theta, sin theta) * scalar_soliton(g_eff=n2)
    g_eff = 0.5 * sim.k * sim.n2 * c * epsilon_0
    psi_s_0 = _bright_soliton_1d(sim.X, 0.0, sim.k, g_eff, w0)
    psi_s_L = _bright_soliton_1d(sim.X, L, sim.k, g_eff, w0)
    theta = 0.37 * np.pi
    E0 = np.stack([np.cos(theta) * psi_s_0, np.sin(theta) * psi_s_0])
    E_exact = np.stack([np.cos(theta) * psi_s_L, np.sin(theta) * psi_s_L])

    errs_4 = []
    for n_steps in (8, 16, 32):
        sim.delta_z = L / n_steps
        sim.propagator = None
        out_4 = sim.out_field(E0, L, precision="fourth", verbose=False, plot=False, normalize=False)
        errs_4.append(np.linalg.norm(out_4 - E_exact) / np.linalg.norm(E_exact))
    order_4 = np.log2(errs_4[0] / errs_4[1])
    assert 3.8 < order_4 < 4.2, f"Expected ~4th order Manakov Yoshida, got {order_4:.3f}"
    assert errs_4[-1] < 5e-7
