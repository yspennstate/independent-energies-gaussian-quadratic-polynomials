"""Exterior conditioning experiment.  Writes data_ext_n.npz in the current directory.

For the anticommutator of two GUE matrices, one sample gives
U = exp(-sum phi(n rho(0) lambda_i)) and three statistics of the eigenvalues
with |lambda| >= d: how many lie below -d, how many above d, and their sum.
Run with: python3 sim2.py
"""
import time
from multiprocessing import Pool

import numpy as np

from sim import anticommutator_eigs, density

D = 0.5
HEIGHT = 2.0


def phi(x):
    out = np.zeros_like(x)
    inside = np.abs(x) < 1.0
    out[inside] = HEIGHT * np.exp(1.0 - 1.0 / (1.0 - x[inside] ** 2))
    return out


def job(args):
    n, count, seed = args
    rng = np.random.default_rng(seed)
    rho = density(0.0)[0]
    out = np.empty((count, 4))
    for s in range(count):
        ev = anticommutator_eigs(n, 2, rng)
        lo, hi = ev[ev <= -D], ev[ev >= D]
        out[s] = (np.exp(-phi(n * rho * ev).sum()), len(lo), len(hi), lo.sum() + hi.sum())
    return out


def main():
    t0 = time.time()
    res = {}
    with Pool(5) as pool:
        for n, total in [(8, 1000000), (16, 1000000), (32, 600000), (64, 300000),
                         (128, 100000), (256, 30000)]:
            chunk = total // 100
            a = np.concatenate(pool.map(job, [(n, chunk, [15, n, k]) for k in range(100)]))
            res["n%d" % n] = a.astype(np.float32)
            np.savez_compressed("data_ext_n.npz", **res)
            print("ext", n, a.shape, a[:, 0].mean(), a[:, 0].std(), time.time() - t0, flush=True)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
