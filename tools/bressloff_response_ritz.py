"""Response-metric Ritz witnesses for a generally nonsymmetric physical Jacobian."""
import numpy as np


def response_ritz(metric, jacobian, translations, seeds, dimension):
    """Enlarge a real trial space with its top residual in the M inner product.

    For J=mu D M-I, M J is symmetric. Each trial quotient bounds the
    largest physical eigenvalue from below even before the residual is small.
    """
    n, t = translations.shape
    basis = np.empty((n,t+dimension),order="F")
    dual = np.empty_like(basis)
    images = np.empty((n,dimension),order="F")

    def append(x,k):
        x = x.copy()
        v, w = basis[:,:k], dual[:,:k]
        for _ in range(2):
            x -= v @ (w.T @ x)
        if np.linalg.norm(x) < 1e-13:
            return False
        z = metric(x)
        squared = float(x @ z)
        if not squared > 0:
            raise ArithmeticError("Nonpositive response metric")
        basis[:,k], dual[:,k] = x/np.sqrt(squared), z/np.sqrt(squared)
        return True

    for j in range(t):
        if not append(translations[:,j],j):
            raise ValueError("Dependent translations")
    k = 0
    for x in seeds.T:
        if k < dimension and append(x,t+k):
            k += 1
    if not k:
        raise ValueError("No independent seed")
    calculated, history = 0, []
    while True:
        for j in range(calculated,k):
            images[:,j] = jacobian(basis[:,t+j])
        calculated = k
        projected = dual[:,t:t+k].T @ images[:,:k]
        skew = float(np.max(abs(projected-projected.T)))
        if skew > 1e-10:
            raise ArithmeticError("Jacobian fails the metric symmetry check")
        values, modes = np.linalg.eigh((projected+projected.T)/2)
        rate = float(values[-1])
        history.append(rate)
        x = basis[:,t:t+k] @ modes[:,-1]
        r = images[:,:k] @ modes[:,-1] - rate*x
        if k == dimension or not append(r,t+k):
            break
        k += 1
    perp = r - basis[:,:t] @ (dual[:,:t].T @ r)
    def norm(a):
        return float(np.sqrt(max(0.,a @ metric(a))))
    return dict(dimension=k, ritz_history=history, matrix_asymmetry=skew,
                leading=dict(ritz_rate=rate, eigen_residual=norm(r),
                             projected_eigen_residual=norm(perp),
                             translation_share=float(np.linalg.norm(dual[:,:t].T @ x)**2)))
