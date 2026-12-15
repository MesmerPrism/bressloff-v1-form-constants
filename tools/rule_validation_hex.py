"""Taylor coefficients of the Rule stroboscopic map on a hexagonal torus."""
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit

from rule_crosscheck import periodic_state, TAU, WEIGHTS


def coefficients(period, sign, n):
    """Project onto one critical Fourier shell. Return signed map coefficients."""
    from rule_validation import tangent

    if n < 7 or sign not in (-1, 1):
        raise ValueError("Resolving all third harmonics needs at least seven samples per axis")
    state, _ = periodic_state(period, .4)
    point = tangent(period, sign, 0., [*state, .4, .55])
    initial, amplitude, beta = point[:2], point[2], point[3]
    modes = np.rint(np.fft.fftfreq(n) * n)
    x, y = np.meshgrid(modes, modes, indexing="ij")
    norm2 = x*x + y*y - x*y  # primitive reciprocal vectors meet at 120 degrees
    shell = norm2 == 1.
    gain = np.exp(-beta**2 * norm2[..., None] * np.array([1., 2.5**2]) / 4.)
    identity = np.eye(2)
    kernels = WEIGHTS * gain[..., None, :]

    def rates(t, u):
        drive = amplitude * expit(50. * (math.sin(math.tau * t / period) - .8))
        return expit(WEIGHTS @ u + [drive-2., -3.5])

    def advance(fn, field):
        data = np.concatenate((initial, field.ravel()))
        sol = solve_ivp(fn, (0., period), data, method="DOP853", rtol=2e-10,
                        atol=2e-12, max_step=period/32.)
        if not sol.success or max(abs(sol.y[:2, -1]-initial)) > 1e-7:
            raise ArithmeticError("The base orbit failed to close")
        return sol.y[2:, -1].reshape(field.shape)

    def monodromy_rhs(t, z):
        rate = rates(t, z[:2])
        jac = ((rate*(1.-rate))[:, None] * kernels - identity) / TAU[:, None]
        tangent_rate = jac @ z[2:].reshape(kernels.shape)
        return np.concatenate(((rate-z[:2])/TAU, tangent_rate.ravel()))

    matrix = advance(monodromy_rhs, np.broadcast_to(identity, kernels.shape))
    spectrum, vectors = np.linalg.eig(matrix[1, 0])
    index = np.argmin(abs(spectrum-sign))
    v = vectors[:, index].real
    v *= np.sign(v[0])  # unit right eigenvector with positive excitatory component
    w = np.linalg.inv(vectors)[index].real
    w /= w @ v
    projector = np.outer(v, w)

    def jet_rhs(t, z):
        rate = rates(t, z[:2])
        d1 = rate*(1.-rate)
        d2 = d1*(1.-2.*rate)
        d3 = d1*(1.-6.*d1)
        fields = z[2:].reshape(3, n, n, 2)
        filtered = np.fft.ifft2(np.fft.fft2(fields, axes=(1, 2))*gain, axes=(1, 2))
        j1, j2, j3 = filtered.real @ WEIGHTS.T
        response = np.stack((d1*j1, d1*j2 + .5*d2*j1*j1,
                             d1*j3 + d2*j1*j2 + d3*j1**3/6.))
        return np.concatenate(((rate-z[:2])/TAU, ((response-fields)/TAU).ravel()))

    # h solves (I-M) h = B minus its resonant component. For multiplier -1
    # every quadratic is nonresonant, including projections onto the shell.
    operator = identity - matrix
    if sign == 1:
        operator[shell] += projector
    axes = (0, 1)

    def jet(two_modes):
        seed = np.zeros((n, n, 2))
        seed[1, 0] = seed[-1, 0] = v
        if two_modes:
            seed[0, 1] = seed[0, -1] = v
        start = np.zeros((3, n, n, 2))
        start[0] = np.fft.ifft2(seed, axes=axes, norm="forward").real
        bare = advance(jet_rhs, start)
        quadratic = np.fft.fft2(bare[1], axes=axes, norm="forward").real
        forcing = quadratic.copy()
        if sign == 1:
            forcing[shell] -= forcing[shell] @ projector.T
        correction = np.linalg.solve(operator, forcing[..., None])[..., 0]
        start[1] = np.fft.ifft2(correction, axes=axes, norm="forward").real
        corrected = advance(jet_rhs, start)
        q = np.fft.fft2(corrected[1], axes=axes, norm="forward").real
        cubic = np.fft.fft2(corrected[2], axes=axes, norm="forward").real
        discrepancy = np.max(abs(q - correction - (quadratic - forcing)))
        # Check the cubic projection independently by integrating the full
        # nonlinear field with positive and negative initial amplitudes.
        def direct(t, z):
            drive = amplitude * expit(50. * (math.sin(math.tau * t / period) - .8))
            u = z.reshape(n, n, 2)
            avg = np.fft.ifft2(np.fft.fft2(u, axes=axes) * gain, axes=axes).real
            rate = expit(avg @ WEIGHTS.T + [drive-2., -3.5])
            return ((rate-u)/TAU).ravel()

        def component(eps):
            base = initial + eps * start[0] + eps**2 * start[1]
            out = solve_ivp(direct, (0., period), base.ravel(), method="DOP853",
                            rtol=2e-12, atol=1e-14, max_step=period/40.)
            if not out.success:
                raise ArithmeticError(out.message)
            image = out.y[:, -1].reshape(n, n, 2)
            return float(w @ np.fft.fft2(image, axes=axes, norm="forward").real[1, 0])

        h = 2e-4
        def slope(eps):
            return (component(eps)-component(-eps))/(2.*eps)

        estimate = (slope(h)-slope(h/2.))/(0.75*h*h)
        projected = float(w @ cubic[1, 0])
        return (float(w @ (q-correction)[1, 1]), projected, float(discrepancy),
                abs(estimate-projected))

    _, stripe, err1, fd1 = jet(False)
    triad, mixed, err2, fd2 = jet(True)
    return dict(period_ms=period, critical_sign=sign, drive=float(amplitude), beta=float(beta),
                n=n, a=triad if sign == 1 else 0., b=-sign*stripe, c=-sign*(mixed-stripe),
                critical_multiplier_error=float(abs(spectrum[index]-sign)),
                quadratic_residual=max(err1, err2),
                cubic_difference_check=max(fd1, fd2),
                noncritical_radius=float(max(np.max(abs(np.linalg.eigvals(matrix[~shell]))),
                                             abs(spectrum[1-index]))))
