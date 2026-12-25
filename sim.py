"""Samples for the figures.  Writes data_*.npz in the current directory.

X, Y are GUE (beta=2) or GOE (beta=1) with E|X_ij|^2 = 1/n, i != j.
Run with: python3 sim.py
"""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from multiprocessing import Pool

import numpy as np

L = np.sqrt((11 + 5 * np.sqrt(5)) / 2)


def stieltjes_w(E):
    """Root with positive imaginary part of E w^3 - w^2 - E w - 1 = 0."""
    if abs(E) < 1e-12:
        return 1j
    r = np.roots([E, -1.0, -E, -1.0])
    return r[np.argmax(r.imag)]


def density(E):
    E = np.atleast_1d(E)
    return np.array([max(stieltjes_w(e).imag, 0.0) / np.pi if abs(e) < L else 0.0
                     for e in E])


def gauss_matrix(n, beta, rng):
    if beta == 2:
        G = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2)
    else:
        G = rng.standard_normal((n, n))
    return (G + G.conj().T) / np.sqrt(2 * n)


def anticommutator_eigs(n, beta, rng):
    X = gauss_matrix(n, beta, rng)
    Y = gauss_matrix(n, beta, rng)
    H = X @ Y
    return np.linalg.eigvalsh(H + H.conj().T)


def spectra_job(args):
    n, beta, count, seed = args
    rng = np.random.default_rng(seed)
    return np.array([anticommutator_eigs(n, beta, rng) for _ in range(count)])


def spectra(pool, n, beta, total, seed, chunk):
    jobs = [(n, beta, chunk, [seed, n, beta, k]) for k in range(total // chunk)]
    return np.concatenate(pool.map(spectra_job, jobs))


def counts_job(args):
    """Window counts and labelled eigenvalues at the energies +1 and -1."""
    n, count, seed, ell, idx = args
    rng = np.random.default_rng(seed)
    rho = density(1.0)[0]
    half = ell / (2 * n * rho)
    out = np.empty((count, 4))
    for s in range(count):
        ev = anticommutator_eigs(n, 2, rng)
        out[s, 0] = np.count_nonzero(np.abs(ev - 1.0) <= half)
        out[s, 1] = np.count_nonzero(np.abs(ev + 1.0) <= half)
        out[s, 2] = ev[idx[0]]
        out[s, 3] = ev[idx[1]]
    return out


def free_cdf(x):
    g = np.linspace(-L, x, 4001)
    mid = 0.5 * (g[1:] + g[:-1])
    return float(np.sum(density(mid)) * (g[1] - g[0]))


def smin_job(args):
    """Smallest singular value of D* for three quadratic polynomials."""
    n, seed = args
    rng = np.random.default_rng([seed, n, 77])
    X = gauss_matrix(n, 2, rng)
    Y = gauss_matrix(n, 2, rng)
    I = np.eye(n)
    KX = np.kron(X, I) + np.kron(I, X.T)      # B -> XB + BX
    KY = np.kron(Y, I) + np.kron(I, Y.T)
    from scipy.linalg import eigh
    low = lambda M: float(eigh(M, eigvals_only=True, subset_by_index=[0, 0],
                               overwrite_a=True, check_finite=False)[0])
    anti = np.sqrt(max(low(KX @ KX + KY @ KY), 0.0))          # XY+YX
    G2 = KX @ KX + np.eye(n * n)                              # X^2 + Y
    lin = np.sqrt(max(low(G2), 0.0))
    lam = np.linalg.eigvalsh(X)
    single = float(np.min(np.abs(lam[:, None] + lam[None, :])))  # X^2
    # XYX:  D*B = (YXB + BXY, XBX)
    KH = np.kron(Y @ X, I) + np.kron(I, (X @ Y).T)
    KS = np.kron(X, X.T)
    cube = np.sqrt(max(low(KH.conj().T @ KH + KS.conj().T @ KS), 0.0))
    return (n, anti, lin, single, cube)


def main():
    t0 = time.time()
    open("sim.pid", "w").write(str(os.getpid()))

    def check_stop():
        if os.path.exists("STOP"):
            raise SystemExit("stop file found")

    which = sys.argv[1:] or ["bulk", "goe", "counts", "exterior", "smin"]
    with Pool(5) as pool:
        if "bulk" in which:
            ev = spectra(pool, 400, 2, 4000, 11, 100)
            np.savez_compressed("data_bulk.npz", ev=ev)
            print("bulk", ev.shape, time.time() - t0, flush=True)
        if "goe" in which:
            ev = spectra(pool, 400, 1, 4000, 12, 100)
            np.savez_compressed("data_goe.npz", ev=ev)
            print("goe", ev.shape, time.time() - t0, flush=True)
        if "exterior" in which:
            ev = spectra(pool, 100, 2, 100000, 13, 1000)
            np.savez_compressed("data_exterior.npz", ev=ev.astype(np.float32))
            print("exterior", ev.shape, time.time() - t0, flush=True)
        if "counts" in which:
            table = []
            for n, total in [(4, 4000000), (6, 4000000), (8, 4000000), (12, 2000000),
                             (16, 2000000), (24, 1000000), (32, 1000000),
                             (64, 400000), (128, 100000), (256, 20000)]:
                check_stop()
                F1, F2 = free_cdf(1.0), free_cdf(-1.0)
                idx = (min(int(n * F1), n - 1), int(n * F2))
                chunk = total // 100
                jobs = [(n, chunk, [14, n, k], 1.0, idx) for k in range(100)]
                res = pool.map(counts_job, jobs)
                blocks = []
                for r in res:
                    c = r - r.mean(axis=0)
                    cov = c.T @ c / len(r)
                    blocks.append([r[:, 0].mean(), r[:, 1].mean(), cov[0, 0], cov[1, 1],
                                   cov[0, 1], cov[2, 2], cov[3, 3], cov[2, 3]])
                table.append(np.array(blocks))
                np.savez("data_counts.npz", ns=np.array([4, 6, 8, 12, 16, 24, 32, 64, 128, 256][:len(table)]),
                         blocks=np.array(table), idx=np.array(idx))
                m = np.array(blocks).mean(axis=0)
                print("counts", n, idx, "corr_win", m[4] / np.sqrt(m[2] * m[3]),
                      "corr_lab", m[7] / np.sqrt(m[5] * m[6]), time.time() - t0, flush=True)
        if "smin" in which:
            rows = []
            for n, total in [(4, 400), (6, 400), (8, 400), (12, 400), (16, 200),
                             (24, 100), (32, 60), (48, 20), (64, 10)]:
                check_stop()
                jobs = [(n, k) for k in range(total)]
                if n >= 48:
                    res = [smin_job(j) for j in jobs]
                else:
                    res = pool.map(smin_job, jobs)
                rows.extend(res)
                np.savez("data_smin.npz", rows=np.array(rows))
                a = np.array(res)
                print("smin", n, np.median(a[:, 1:], axis=0), a[:, 1:].min(axis=0),
                      time.time() - t0, flush=True)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
