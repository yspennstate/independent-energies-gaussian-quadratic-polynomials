"""Draws the figures from data_*.npz (see sim.py and sim2.py).

Run with: python3 figures.py
Writes fig_*.pdf and stats.txt in the current directory.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim import L, density, stieltjes_w

plt.rcParams.update({
    "pdf.fonttype": 42, "font.size": 9, "mathtext.fontset": "cm", "font.family": "serif",
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "legend.frameon": False,
    "figure.constrained_layout.use": True,
})
BLUE, RED, GREEN, GREY = "#000000", "#585858", "#8a8a8a", "#b4b4b4"
LOG = open("stats.txt", "w")


def say(*a):
    print(*a, flush=True)
    print(*a, file=LOG, flush=True)


def save(fig, name):
    fig.savefig(name, metadata={"CreationDate": None})
    plt.close(fig)
    say("wrote", name)


# ---------------------------------------------------------------- sine kernel
GLX, GLW = np.polynomial.legendre.leggauss(60)


def fredholm(a, b, weight=None):
    """det(I - h K) on [a, b] for the sine kernel of intensity one."""
    x = 0.5 * (b - a) * GLX + 0.5 * (a + b)
    w = 0.5 * (b - a) * GLW
    if weight is not None:
        w = w * weight(x)
    q = np.sqrt(w)
    K = np.sinc(x[:, None] - x[None, :])
    return float(np.linalg.det(np.eye(len(x)) - q[:, None] * K * q[None, :]))


def gap(s):
    return 1.0 if s <= 0 else fredholm(0.0, s)


def spacing_density(s, E, h=2e-3):
    return np.array([(E(v + h) - 2 * E(v) + E(v - h)) / h ** 2 for v in s])


def sup_gap(s):
    return gap(s / 2) ** 2


def number_variance(s):
    r = np.linspace(0, s, 4001)
    f = (s - r) * np.sinc(r) ** 2
    return s - 2 * float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(r)))


RHO = lambda e: float(density(e)[0])
EGRID = np.linspace(-L, L, 4001)
RGRID = density(EGRID)


# ---------------------------------------------------------------- 1 density
def fig_density():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=True)
    for ax, fname, label in [(axes[0], "data_bulk.npz", r"complex, $\beta=2$"),
                             (axes[1], "data_goe.npz", r"real, $\beta=1$")]:
        ev = np.load(fname)["ev"]
        hist, edges = np.histogram(ev.ravel(), bins=120, range=(-L - 0.15, L + 0.15), density=True)
        ax.stairs(hist, edges, color=GREY, fill=True, alpha=0.55, label=r"$n=400$")
        ax.plot(EGRID, RGRID, color=BLUE, label=r"$\rho$")
        for e in (-1, 0, 1):
            ax.plot([e], [0], marker="^", color=RED, clip_on=False, zorder=5)
        ax.set_title(label)
        ax.set_xlabel(r"$\lambda$")
        ax.set_ylim(0, None)
        cdf_err = np.max(np.abs(np.cumsum(hist * np.diff(edges))
                                - np.cumsum(RHO_on(edges) * np.diff(edges))))
        say("density", fname, "max cdf difference", cdf_err,
            "extreme eigenvalues", ev.min(), ev.max(), "L", L)
    axes[0].set_ylabel("density")
    axes[0].legend(loc="upper left")
    save(fig, "fig_density.pdf")


def RHO_on(edges):
    return density(0.5 * (edges[1:] + edges[:-1]))


# ---------------------------------------------------------------- 2 stability
def fig_stability():
    E = np.linspace(-L + 1e-4, L - 1e-4, 1201)
    w = np.array([stieltjes_w(e) for e in E])
    r2, r3 = -1 / (1 + w), 1 / (1 - w)
    det = np.abs(1 - w ** 2 * (r2 ** 2 + r3 ** 2))
    ward = np.abs(w) ** 2 * (np.abs(r2) ** 2 + np.abs(r3) ** 2)
    say("stability: max |ward-1|", np.max(np.abs(ward - 1)), "det at 0", det[600],
        "max |w r_j|", np.max(np.abs(w * r2)), np.max(np.abs(w * r3)))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3))
    axes[0].plot(E, np.abs(w * r2), color=BLUE, label=r"$|wr_2|$")
    axes[0].plot(E, np.abs(w * r3), color=RED, ls=":", lw=1.6, label=r"$|wr_3|$")
    axes[0].plot(E, np.abs(w), color=GREEN, ls="--", label=r"$|w|$")
    axes[0].axhline(1, color=GREY, lw=0.7)
    axes[0].set_ylim(0, 1.08)
    axes[0].legend(loc="lower center", ncol=3)
    axes[1].plot(E, det, color=BLUE)
    axes[1].set_ylim(0, None)
    axes[1].set_title(r"$|1-w^2(r_2^2+r_3^2)|$")
    for ax in axes:
        ax.set_xlabel(r"$E$")
    save(fig, "fig_stability.pdf")


# ---------------------------------------------------------------- 3, 4 spacings
def spacings(ev, e, half=0.15):
    lo, hi = ev[:, :-1], ev[:, 1:]
    mid = 0.5 * (lo + hi)
    keep = np.abs(mid - e) < half
    rho = np.interp(mid[keep], EGRID, RGRID)
    return ev.shape[1] * rho * (hi - lo)[keep]


def fig_spacing(fname, out, curve, label):
    ev = np.load(fname)["ev"]
    s = np.linspace(2e-3, 3.2, 161)
    p = curve(s)
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1), sharey=True)
    for ax, e in zip(axes, (-1.0, 0.0, 1.0)):
        g = spacings(ev, e)
        ax.hist(g, bins=40, range=(0, 3.2), density=True, color=GREY, alpha=0.6)
        ax.plot(s, p, color=BLUE, label=label)
        ax.set_title(r"$E=%g$" % e)
        ax.set_xlabel(r"$s$")
        hist, edges = np.histogram(g, bins=40, range=(0, 3.2), density=True)
        ref = curve(0.5 * (edges[1:] + edges[:-1]))
        say("spacing", fname, "E", e, "count", len(g), "mean", g.mean(),
            "L1 distance to curve", float(np.sum(np.abs(hist - ref)) * (edges[1] - edges[0])))
    axes[0].set_ylim(0, 1.25 * p.max())
    axes[0].legend(loc="upper right", fontsize=7)
    save(fig, out)


def surmise1(s):
    return np.pi / 2 * s * np.exp(-np.pi * s ** 2 / 4)


# ---------------------------------------------------------------- 5 squared spectrum
def fig_composite():
    ev = np.load("data_bulk.npz")["ev"]
    n = ev.shape[1]
    t = np.sort(ev ** 2, axis=1)
    # distribution function of the limit law of A^2
    x = np.linspace(0, L, 20001)
    r = density(x)
    F = np.concatenate([[0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(x))]) * 2
    u = n * np.interp(np.sqrt(t), x, F)
    u0 = n * np.interp(1.0, x, F)
    spac = np.diff(u, axis=1)
    mid = 0.5 * (u[:, 1:] + u[:, :-1]) - u0
    g = spac[np.abs(mid) < 25]
    s = np.linspace(2e-3, 3.2, 161)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
    axes[0].hist(g, bins=40, range=(0, 3.2), density=True, color=GREY, alpha=0.6)
    axes[0].plot(s, spacing_density(s, sup_gap), color=BLUE, label="two sine processes")
    axes[0].plot(s, spacing_density(s, gap), color=RED, ls="--", label="one sine process")
    axes[0].set_xlabel(r"$s$")
    axes[0].set_title("spacing density")
    axes[0].legend(loc="upper right", fontsize=8)
    lengths = np.linspace(0.25, 6, 24)
    centres = u0 + np.arange(-18, 19, 6.0)
    emp = []
    for ell in lengths:
        counts = np.array([[np.searchsorted(row, c + ell / 2) - np.searchsorted(row, c - ell / 2)
                            for c in centres] for row in u])
        emp.append(np.mean((counts - counts.mean(axis=0)) ** 2))
    emp = np.array(emp)
    two = np.array([2 * number_variance(v / 2) for v in lengths])
    one = np.array([number_variance(v) for v in lengths])
    axes[1].plot(lengths, emp, "o", ms=3, color="black", label=r"$n=400$")
    axes[1].plot(lengths, two, color=BLUE, label="two sine processes")
    axes[1].plot(lengths, one, color=RED, ls="--", label="one sine process")
    axes[1].set_xlabel(r"$s$")
    axes[1].set_title("number variance")
    axes[1].set_ylim(0, None)
    axes[1].legend(loc="lower right", fontsize=8)
    hist, edges = np.histogram(g, bins=40, range=(0, 3.2), density=True)
    c = 0.5 * (edges[1:] + edges[:-1])
    w = edges[1] - edges[0]
    say("composite: spacings", len(g), "mean", g.mean(),
        "L1 to two", np.sum(np.abs(hist - spacing_density(c, sup_gap))) * w,
        "L1 to one", np.sum(np.abs(hist - spacing_density(c, gap))) * w)
    say("composite: number variance max error to two", np.max(np.abs(emp - two)),
        "to one", np.max(np.abs(emp - one)), "at s=6", emp[-1], two[-1], one[-1])
    save(fig, "fig_composite.pdf")


# ---------------------------------------------------------------- 6 spacing given spacing
def fig_joint():
    ev = np.load("data_bulk.npz")["ev"]
    n = ev.shape[1]

    def central(e):
        out = np.empty(len(ev))
        for i, row in enumerate(ev):
            j = np.searchsorted(row, e)
            out[i] = n * RHO(e) * (row[j] - row[j - 1])
        return out

    a, b = central(1.0), central(-1.0)
    q1, q2 = np.quantile(b, [1 / 3, 2 / 3])
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4))
    bins = np.linspace(0, 3.6, 19)
    axes[0].hist(a, bins=bins, density=True, color=GREY, alpha=0.5, label="all samples")
    axes[0].hist(a[b <= q1], bins=bins, density=True, histtype="step", color=BLUE,
                 label=r"short gap at $-1$")
    axes[0].hist(a[b >= q2], bins=bins, density=True, histtype="step", color=RED, ls="--",
                 label=r"long gap at $-1$")
    axes[0].set_xlabel(r"gap at $+1$")
    axes[0].legend(fontsize=8)
    axes[1].plot(a, b, ".", ms=1.2, color=BLUE, alpha=0.4)
    axes[1].set_xlabel(r"gap at $+1$")
    axes[1].set_ylabel(r"gap at $-1$")
    say("joint gaps: samples", len(a), "corr", np.corrcoef(a, b)[0, 1],
        "mean gap at +1 given short/long at -1", a[b <= q1].mean(), a[b >= q2].mean(),
        "se", a.std() / np.sqrt(len(a) / 3))
    save(fig, "fig_joint.pdf")


# ---------------------------------------------------------------- 7 correlations against n
def fig_correlations():
    d = np.load("data_counts.npz")
    ns, blocks = d["ns"], d["blocks"]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for cols, colour, marker, label in [((4, 2, 3), BLUE, "o", "counts in local windows"),
                                        ((7, 5, 6), RED, "s", "eigenvalues with fixed labels")]:
        i, j, k = cols
        per_block = blocks[:, :, i] / np.sqrt(blocks[:, :, j] * blocks[:, :, k])
        m = blocks.mean(axis=1)
        val = m[:, i] / np.sqrt(m[:, j] * m[:, k])
        se = per_block.std(axis=1) / np.sqrt(per_block.shape[1])
        ax.errorbar(ns, val, yerr=2 * se, marker=marker, ms=3.5, color=colour, capsize=2,
                    ls="-" if marker == "o" else "--",
                    label=label)
        for n, v, e in zip(ns, val, se):
            say("corr", label, "n", int(n), "value", float(v), "se", float(e))
    ax.axhline(0, color=GREY, lw=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(int(v)) for v in ns])
    ax.set_xlabel(r"$n$")
    ax.set_ylabel("correlation")
    ax.legend(loc="center right", fontsize=8)
    save(fig, "fig_correlations.pdf")


# ---------------------------------------------------------------- 8 exterior conditioning
def lower_bound(u, keys):
    a, b = slice(0, None, 2), slice(1, None, 2)
    _, idx = np.unique(keys, axis=0, return_inverse=True)
    idx = idx.ravel()
    m = idx.max() + 1
    num = np.bincount(idx[a], u[a], minlength=m)
    den = np.bincount(idx[a], minlength=m)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = num / den
    sign = np.where(den > 0, np.sign(mean - u[a].mean()), 0.0)
    v = sign[idx[b]] * (u[b] - u[b].mean())
    return v.mean(), v.std() / np.sqrt(len(v))


def fig_exterior():
    d = np.load("data_ext_n.npz")
    ns = sorted(int(k[1:]) for k in d.files)
    limit = fredholm(-1.0, 1.0, lambda x: 1 - np.exp(-2.0 * np.exp(1 - 1 / (1 - x ** 2))))
    say("exterior: sine value of E U", limit)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
    plain, fine, se_p, se_f = [], [], [], []
    for n in ns:
        a = d["n%d" % n].astype(float)
        u, lo, hi, tot = a.T
        keys = np.stack([lo, hi], axis=1).astype(np.int64)
        v, e = lower_bound(u, keys)
        plain.append(v)
        se_p.append(e)
        # add five classes of the exterior sum inside each pair of counts
        cls = np.zeros(len(u), dtype=np.int64)
        _, idx = np.unique(keys, axis=0, return_inverse=True)
        idx = idx.ravel()
        for g in np.unique(idx):
            sel = idx == g
            cuts = np.quantile(tot[sel], [0.2, 0.4, 0.6, 0.8])
            cls[sel] = np.searchsorted(cuts, tot[sel])
        v2, e2 = lower_bound(u, np.stack([idx, cls], axis=1))
        fine.append(v2)
        se_f.append(e2)
        say("exterior n", n, "samples", len(u), "E U", u.mean(), "bound(counts)", v, e,
            "bound(counts+sum)", v2, e2)
        if n in (8, 32, 128):
            k = n - lo - hi
            z = (k - k.mean()) / k.std()
            xs, ys = [], []
            for val in np.unique(k):
                sel = k == val
                if sel.sum() >= 400:
                    xs.append(z[sel][0])
                    ys.append(u[sel].mean())
            colour, style = {8: (RED, "s--"), 32: (GREEN, "^-."), 128: (BLUE, "o-")}[n]
            axes[1].plot(xs, ys, style, ms=3, color=colour, label=r"$n=%d$" % n)
    axes[0].errorbar(ns, plain, yerr=2 * np.array(se_p), marker="o", ms=3.5, color=BLUE,
                     capsize=2, label="exterior counts")
    axes[0].errorbar(ns, fine, yerr=2 * np.array(se_f), marker="s", ms=3.5, color=RED, ls="--",
                     capsize=2, label="counts and exterior sum")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(ns)
    axes[0].set_xticklabels([str(v) for v in ns])
    axes[0].axhline(0, color=GREY, lw=0.7)
    axes[0].set_ylim(-0.005, None)
    axes[0].set_xlabel(r"$n$")
    axes[0].set_title("estimate from below")
    axes[0].legend(fontsize=8)
    axes[1].axhline(limit, color=GREEN, ls=":", lw=0.9, label="sine process")
    axes[1].set_xlabel("standardised number of interior eigenvalues")
    axes[1].set_title(r"$\mathbb{E}[U\mid$ interior number$]$")
    axes[1].legend(fontsize=8)
    save(fig, "fig_exterior.pdf")


# ---------------------------------------------------------------- 9 adjoint differential
def fig_smin():
    rows = np.load("data_smin.npz")["rows"]
    ns = np.unique(rows[:, 0]).astype(int)
    names = [r"$xy+yx$", r"$x^2+y$", r"$x^2$ (composite)", r"$xyx$ (degree three)"]
    cols = [BLUE, GREEN, RED, "black"]
    marks = ["o", "s", "^", "d"]
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    for c in range(rows.shape[1] - 1):
        med, low = [], []
        for n in ns:
            v = rows[rows[:, 0] == n, c + 1]
            med.append(np.median(v))
            low.append(v.min())
        ax.plot(ns, med, marker=marks[c], ms=3.5, color=cols[c], label=names[c])
        ax.plot(ns, np.maximum(low, 1e-7), color=cols[c], ls=":", lw=0.9)
        say("smin", names[c], "median", [float("%.3g" % v) for v in med])
        say("smin", names[c], "minimum", [float("%.3g" % v) for v in low])
    say("smin n", [int(v) for v in ns], "samples", [int((rows[:, 0] == n).sum()) for n in ns])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(v) for v in ns])
    ax.set_xlabel(r"$n$")
    ax.set_ylabel("smallest singular value")
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "fig_smin.pdf")


# ---------------------------------------------------------------- 10 cutoffs
def bump(t):
    """Smooth, equal to 1 for |t| <= 1/2 and to 0 for |t| >= 1."""
    u = np.clip(2 * np.abs(t) - 1, 0, 1)
    with np.errstate(divide="ignore", over="ignore"):
        a = np.where(u < 1, np.exp(-1 / np.maximum(1 - u, 1e-300)), 0.0)
        b = np.where(u > 0, np.exp(-1 / np.maximum(u, 1e-300)), 0.0)
    return a / (a + b)


DELTA = 0.5


def cutoff(x, l):
    return sum(bump(x / (DELTA * 2.0 ** -j)) for j in range(1, l + 1)) / l


def energy(l, order):
    gx, gw = np.polynomial.legendre.leggauss(order)
    pos = [0.0] + [DELTA * 2.0 ** -k for k in range(l + 3, -1, -1)]
    pos += list(np.linspace(DELTA, L, 7)[1:])
    edges = np.array(sorted(set([-v for v in pos] + pos)))
    x = np.concatenate([0.5 * (b - a) * gx + 0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])])
    w = np.concatenate([0.5 * (b - a) * gw for a, b in zip(edges[:-1], edges[1:])])
    w = w * density(x)
    f = cutoff(x, l)
    h = 1e-7 * DELTA * 2.0 ** -l
    deriv = (cutoff(x + h, l) - cutoff(x - h, l)) / (2 * h)
    dx = x[:, None] - x[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        q = (f[:, None] - f[None, :]) / dx
    np.fill_diagonal(q, deriv)
    return float(np.sum(w * f ** 2)), float(w @ (q ** 2) @ w)


def fig_cutoffs():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4))
    x = np.linspace(-DELTA * 0.75, DELTA * 0.75, 3001)
    for l, colour, style in [(2, RED, "--"), (4, GREEN, "-."), (8, BLUE, "-")]:
        axes[0].plot(x, cutoff(x, l), color=colour, ls=style, label=r"$k=%d$" % l)
    axes[0].set_xlabel(r"$x-b$")
    axes[0].set_title(r"$f_k$")
    axes[0].legend(fontsize=8)
    ls = np.arange(1, 15)
    vals = []
    for l in ls:
        one, two = energy(int(l), 20)
        one_b, two_b = energy(int(l), 30)
        vals.append(one_b + two_b)
        say("energy k", int(l), "L2 part", one_b, "double integral", two_b,
            "change under refinement", abs(one_b + two_b - one - two), "k times total",
            l * (one_b + two_b))
    axes[1].plot(ls, vals, "o-", ms=3.5, color=BLUE, label=r"$\mathcal{E}_\mu(f_k)$")
    axes[1].plot(ls, vals[-1] * ls[-1] / ls, color=GREY, ls="--", label=r"multiple of $1/k$")
    axes[1].set_xlabel(r"$k$")
    axes[1].set_ylim(0, None)
    axes[1].legend(fontsize=8)
    save(fig, "fig_cutoffs.pdf")


def main():
    import sys
    jobs = {
        "density": fig_density,
        "stability": fig_stability,
        "gue": lambda: fig_spacing("data_bulk.npz", "fig_spacing_gue.pdf",
                                   lambda s: spacing_density(s, gap), "sine, intensity one"),
        "goe": lambda: fig_spacing("data_goe.npz", "fig_spacing_goe.pdf", surmise1,
                                   "Wigner surmise"),
        "composite": fig_composite,
        "joint": fig_joint,
        "correlations": fig_correlations,
        "exterior": fig_exterior,
        "smin": fig_smin,
        "cutoffs": fig_cutoffs,
    }
    for name in sys.argv[1:] or list(jobs):
        jobs[name]()


if __name__ == "__main__":
    main()
