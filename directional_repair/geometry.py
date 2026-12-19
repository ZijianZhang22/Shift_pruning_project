"""CPU/GPU-independent linear algebra for signed pruning-error repair."""
import numpy as np

def top_symmetric(m, k, bottom=False):
    eigen, v = np.linalg.eigh((m + m.T) * 0.5)
    ix = np.argsort(eigen)[:k] if bottom else np.argsort(eigen)[-k:][::-1]
    return v[:, ix], eigen[ix]

def make_bases(error, grad, k, seed=42, fisher=None):
    """Rows are paired e=h_pruned-h_dense and d(KL)/dh_pruned."""
    e, g = np.asarray(error, dtype=np.float64), np.asarray(grad, dtype=np.float64)
    assert e.shape == g.shape and e.ndim == 2 and 0 < k <= min(e.shape)
    assert np.isfinite(e).all() and np.isfinite(g).all()
    m = (e.T @ g + g.T @ e) / (2 * len(e))
    spectrum, eigenvectors = np.linalg.eigh(m)
    signed, pos = eigenvectors[:, -k:][:, ::-1], spectrum[-k:][::-1]
    adverse, neg = eigenvectors[:, :k], spectrum[:k]
    # Uncentered second moments: projection of residual, not centered PCA.
    _, _, vt = np.linalg.svd(e, full_matrices=False)
    _, _, gt = np.linalg.svd(g, full_matrices=False)
    rng = np.random.default_rng(seed)
    random, _ = np.linalg.qr(rng.normal(size=(e.shape[1], k)))
    bases = dict(signed=signed, adverse=adverse, error_pca=vt[:k].T,
                 gradient_pca=gt[:k].T, random=random)
    if fisher is not None:
        f = np.asarray(fisher, dtype=np.float64)
        assert f.shape == e.shape and np.isfinite(f).all()
        _, _, ft = np.linalg.svd(f, full_matrices=False)
        bases["fisher_pca"] = ft[:k].T
    audit = {}
    for key, u in bases.items():
        p = (e @ u) @ u.T
        audit[key] = dict(predicted_first_order_gain=float(np.mean(np.sum(g*p, axis=1))),
                          error_energy_fraction=float(np.sum(p*p)/max(np.sum(e*e),1e-30)),
                          orthogonality_error=float(np.max(np.abs(u.T@u-np.eye(k)))))
    audit["signed_eigenvalues"] = pos.tolist()
    audit["adverse_eigenvalues"] = neg.tolist()
    audit["n_positive_eigenvalues"] = int(np.sum(spectrum > max(1e-12,float(np.abs(spectrum).max())*1e-8)))
    return bases, audit

def fit_ridge(x, error, u, relative_ridge):
    """Learn h -> coefficients of -projection(error); centered dual ridge."""
    x = np.asarray(x, dtype=np.float64)
    y = -np.asarray(error, dtype=np.float64) @ u
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x-xm, y-ym
    gram = xc @ xc.T
    reg = max(float(np.trace(gram)/len(xc))*relative_ridge,1e-10)
    if len(xc) <= x.shape[1]:
        w = xc.T @ np.linalg.solve(gram + reg*np.eye(len(xc)), yc)
    else:
        w = np.linalg.solve(xc.T@xc + reg*np.eye(x.shape[1]), xc.T@yc)
    return dict(w=w.astype(np.float32), mean=xm.astype(np.float32),
                bias=ym.astype(np.float32), u=u.astype(np.float32), ridge=reg)

if __name__ == "__main__":
    rng=np.random.default_rng(8)
    e=rng.normal(size=(256,12))
    # Synthetic case with one beneficial and one adverse correction direction.
    g=e@np.diag([5,3,1,0,0,0,0,0,0,0,-3,-5])
    b,a=make_bases(e,g,2)
    assert a["signed"]["predicted_first_order_gain"] >= a["error_pca"]["predicted_first_order_gain"]
    assert a["signed"]["predicted_first_order_gain"] > 0 > a["adverse"]["predicted_first_order_gain"]
    x=rng.normal(size=(256,12)); e=x.copy()
    f=fit_ridge(x,e,b["signed"],1e-6)
    y=((x-f["mean"])@f["w"]+f["bias"])@f["u"].T
    expected=-(e@b["signed"])@b["signed"].T
    assert np.max(np.abs(y-expected))<1e-3
    print("geometry synthetic tests passed")
