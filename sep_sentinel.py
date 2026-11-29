#!/usr/bin/env python3
"""
SEP-Sentinel 
=================
Can a CubeSat digital twin turn a simple particle counter into a probabilistic
space-weather alarm at Mars?

THE STORY IN PLAIN LANGUAGE
  * A solar storm sends fast charged particles ("solar energetic particles", SEPs) toward Mars.
  * A tiny CubeSat carries a counter: "how many particles hit me in the last 10 minutes?"
  * The counts are random (like raindrops), so a small storm can hide in the noise.
  * Mars blocks part of the sky, and the Sun-ward beam of particles is blocked completely
    when the CubeSat is in Mars' shadow.
  * The digital twin (orbit + eclipse geometry from my final-year 1U CubeSat project) knows
    WHEN the shadow happens. A Bayesian filter keeps a probability for every possible storm
    strength and updates it every 10 minutes.

WHAT IS HONEST ABOUT THIS EXPERIMENT (read before the interview)
  * ALL DATA ARE SIMULATED. Numbers are illustrative, not calibrated to any real instrument.
  * The filter is NOT told the true storm rules. In the simulated "truth", the particles start
    as a Sun-ward beam and become more all-directional over a few hours. The filter assumes a
    fixed 50/50 mix. So the filter's model is deliberately wrong, as real models are.
  * Every alarm is tuned to the same false-alarm rate on storm-free simulations.
  * Results are repeated over several random seeds and reported with their spread.
  * Example storms are chosen by a stated rule (typical = median delay; hard = slow storm that
    starts in shadow), never "best-looking".
  * Every number in outputs/RESULTS.md is written by this code. Do not type numbers by hand.

Run:  python sep_sentinel.py            (about 2-3 minutes)
      python sep_sentinel.py --quick    (small, fast test)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import PowerNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, Rectangle
from scipy.special import gammaln

# ----------------------------------------------------------------------------
# Constants (all in one place so they are easy to change and to explain)
# ----------------------------------------------------------------------------
MU_MARS = 4.282837e13          # m^3/s^2   Mars gravitational parameter
R_MARS = 3389.5e3              # m         Mars radius
DT_S = 600.0                   # s         one count every 10 minutes
BINS_PER_DAY = 144
TBINS = 4 * BINS_PER_DAY       # each simulated window lasts 4 days
WARM = 12                      # ignore the first 2 h (filter settling)

B = 0.3                        # background counts per bin with full view of the sky
W_ASSUME = 0.5                 # what the FILTER assumes: share of a storm arriving from all directions
W_EARLY, W_LATE, TAU_A = 0.1, 0.8, 3.0   # what the TRUTH does: beam early (10% all-direction) -> 80% later, over ~3 h
X_ALERT = 2.0                  # alert level: storm adds 2x the background
FALSE_ALARM = 0.05             # allow ~5% of quiet 4-day windows to contain a false alarm
CAP_H = 24.0                   # a storm not caught within 24 h of crossing the alert level = "missed"
NAMES = {"aware": "Twin-aware Bayes", "blind": "Twin-blind Bayes", "naive": "Naive count threshold"}

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#008a17"
INK, MUTED, GRID, SHADOW = "#191919", "#666666", "#e6e6e6", "#4b5563"
COL = {"aware": BLUE, "blind": GREEN, "naive": ORANGE}
LS = {"aware": "-", "blind": "--", "naive": ":"}
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 150,
})


# ----------------------------------------------------------------------------
# 1. DIGITAL-TWIN PART: where is the CubeSat, what can it "see"?
# ----------------------------------------------------------------------------
def orbit_geometry(alt_km, beta_deg, t_s, phase=0.0):
    """Circular orbit around Mars, frame with the Sun along +x.
    beta_deg: angle between the Sun direction and the orbit plane (0 = longest shadow, 90 = never in shadow).
    Returns position (Mars radii), e_iso (share of the sky NOT blocked by Mars),
    e_beam (1 = the Sun-ward beam reaches the CubeSat, 0 = in Mars' shadow) and in_shadow."""
    r = R_MARS + alt_km * 1e3
    u = np.sqrt(MU_MARS / r ** 3) * np.asarray(t_s, float) + phase
    b = np.radians(beta_deg)
    x, y, z = r * np.cos(u) * np.cos(b), r * np.sin(u), r * np.cos(u) * np.sin(b)
    pos = np.stack([x, y, z], axis=-1) / R_MARS
    in_shadow = (x < 0) & (y ** 2 + z ** 2 < R_MARS ** 2)
    blocked = 0.5 * (1 - np.sqrt(1 - (R_MARS / r) ** 2))
    return pos, (1 - blocked) * np.ones_like(u), (~in_shadow).astype(float), in_shadow


def orbit_period_h(alt_km):
    r = R_MARS + alt_km * 1e3
    return 2 * np.pi * np.sqrt(r ** 3 / MU_MARS) / 3600


# ----------------------------------------------------------------------------
# 2. SIMULATED STORMS AND COUNTS
# ----------------------------------------------------------------------------
def draw_events(K, rng):
    return dict(onset_h=rng.uniform(30, 52, K), amp=np.exp(rng.uniform(np.log(2.5), np.log(12), K)),
                tau_r=rng.uniform(0.5, 2.0, K), tau_d=rng.uniform(8, 30, K))


def storm_profile(t_h, ev):
    """Storm strength x(t) = how many times the background the storm adds (0 = quiet). Fast rise, slow decay."""
    s = np.maximum(t_h[None, :] - ev["onset_h"][:, None], 0.0)
    tr, td = ev["tau_r"][:, None], ev["tau_d"][:, None]
    g = (1 - np.exp(-s / tr)) * np.exp(-s / td)
    gmax = (td / (tr + td)) * (tr / (tr + td)) ** (tr / td)
    return ev["amp"][:, None] * g / gmax


def simulate_windows(K, alt, beta, rng, events=True, ev=None, w_early=W_EARLY):
    t_s = np.arange(TBINS) * DT_S
    t_h = t_s / 3600
    phase = rng.uniform(0, 2 * np.pi, K)
    _, e_iso, e_beam, shadow = orbit_geometry(alt, beta, t_s[None, :], phase[:, None])
    if events:
        ev = ev if ev is not None else draw_events(K, rng)
        x = storm_profile(t_h, ev)
        s = np.maximum(t_h[None, :] - ev["onset_h"][:, None], 0.0)
        # TRUTH: the all-direction share grows from w_early to W_LATE (beam first, scattered later)
        w = np.where(t_h[None, :] >= ev["onset_h"][:, None], W_LATE - (W_LATE - w_early) * np.exp(-s / TAU_A), 0.5)
        onset_idx = np.round(ev["onset_h"] * 3600 / DT_S).astype(int)
        cross_idx = np.where((x >= X_ALERT).any(1), np.argmax(x >= X_ALERT, axis=1), TBINS - 1)
    else:
        x, w = np.zeros((K, TBINS)), np.full((K, TBINS), 0.5)
        onset_idx = cross_idx = np.full(K, TBINS - 1)
    lam = B * (e_iso + x * (w * e_iso + (1 - w) * e_beam))
    return dict(N=rng.poisson(lam), e_iso=e_iso, e_beam=e_beam, shadow=shadow, x=x, onset_idx=onset_idx,
                cross_idx=cross_idx, t_h=t_h, ev=ev, alt=alt, beta=beta, phase=phase)


def take(win, k):
    """A one-storm copy of a batch of windows (keeps the array shapes)."""
    skip = ("t_h", "ev", "alt", "beta")
    out = {key: (v[k:k + 1] if key not in skip else v) for key, v in win.items()}
    out["ev"] = {kk: vv[k:k + 1] for kk, vv in win["ev"].items()}
    return out


# ----------------------------------------------------------------------------
# 3. THE BAYESIAN FILTER (a probability histogram updated every 10 minutes)
# ----------------------------------------------------------------------------
class BayesFilter:
    """Hidden Markov model over storm strength x (90 discrete levels from "none" to 200x background).
    Each step: (1) PREDICT: blur the probabilities a little (storms drift, with a small chance of a sudden jump)
               (2) UPDATE : multiply by how likely the observed count is for each level (Poisson law, using
                            the exposure the twin predicts), then re-normalise so probabilities sum to 1."""
    QS = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)

    def __init__(self, n_states=90, x_min=0.06, x_max=200.0, sigma=1.5, eps=1e-3, w_assume=W_ASSUME):
        self.x = np.r_[0.0, np.logspace(np.log10(x_min), np.log10(x_max), n_states - 1)]
        idx = np.arange(n_states)
        T = np.exp(-0.5 * ((idx[:, None] - idx[None, :]) / sigma) ** 2)
        T /= T.sum(axis=1, keepdims=True)
        self.T = (1 - eps) * T + eps / n_states
        self.alert_states = self.x >= X_ALERT
        self.w = w_assume

    def run(self, N, e_iso, e_beam, keep_post=False):
        K, Tn = N.shape
        S = len(self.x)
        p = np.full((K, S), 0.1 / (S - 1)); p[:, 0] = 0.9
        p_alert, ll = np.zeros((K, Tn)), np.zeros(K)
        qs = np.zeros((len(self.QS), K, Tn))
        post = np.zeros((K, Tn, S)) if keep_post else None
        lgN = gammaln(N + 1.0)
        for t in range(Tn):
            pred = p @ self.T
            ei, eb = e_iso[:, t:t + 1], e_beam[:, t:t + 1]
            lam = B * (ei + self.x[None, :] * (self.w * ei + (1 - self.w) * eb))
            logl = N[:, t:t + 1] * np.log(lam) - lam - lgN[:, t:t + 1]
            m = logl.max(axis=1, keepdims=True)
            q = pred * np.exp(logl - m)
            c = q.sum(axis=1, keepdims=True)
            p = q / c
            ll += np.log(c[:, 0]) + m[:, 0]
            p_alert[:, t] = p[:, self.alert_states].sum(axis=1)
            cdf = np.cumsum(p, axis=1)
            for iq, qv in enumerate(self.QS):
                qs[iq, :, t] = self.x[np.minimum((cdf < qv).sum(axis=1), S - 1)]
            if keep_post:
                post[:, t, :] = p
        return dict(p_alert=p_alert, ll=ll, post=post, q=dict(zip(self.QS, qs)))


def naive_score(N, mean_quiet):
    """The classic detector: counts in the last 3 bins relative to the typical quiet level."""
    c = np.cumsum(N, axis=1)
    s3 = c.copy()
    s3[:, 3:] = c[:, 3:] - c[:, :-3]
    return s3 / (np.minimum(np.arange(1, N.shape[1] + 1), 3)[None, :] * mean_quiet)


def threshold_for(score_quiet):
    """Alarm threshold giving the allowed false-alarm rate on storm-free windows."""
    return np.quantile(score_quiet[:, WARM:].max(axis=1), 1 - FALSE_ALARM)


def rising_edges(score, thr):
    above = score > thr
    above[:, :WARM] = False
    prev = np.concatenate([np.zeros((len(score), 1), bool), above[:, :-1]], axis=1)
    return above & ~prev


def analyse(score, thr, onset_idx, cross_idx):
    """Delay (hours) between the storm crossing the alert level and the first alarm. Missed -> CAP_H."""
    edges = rising_edges(score, thr)
    d = np.full(len(score), CAP_H)
    for k in range(len(score)):
        e = np.where(edges[k])[0]
        e = e[e >= onset_idx[k]]
        if len(e):
            d[k] = min(max((e[0] - cross_idx[k]) * DT_S / 3600, 0.0), CAP_H)
    return d


def alarm_time(score_row, thr, onset_idx, t_h):
    e = np.where(rising_edges(score_row[None, :], thr)[0])[0]
    e = e[e >= onset_idx]
    return None if len(e) == 0 else float(t_h[e[0]])


def estimation_scores(q, x_true, onset_idx):
    """Accuracy of the storm-strength estimate while the storm is above the alert level."""
    t = np.arange(x_true.shape[1])[None, :]
    mask = (x_true >= X_ALERT) & (t >= onset_idx[:, None])
    err = np.abs(np.log10(np.maximum(q[0.5], 0.03)[mask] / x_true[mask]))
    cover = {nom: float(np.mean((x_true[mask] >= q[lo][mask]) & (x_true[mask] <= q[hi][mask])))
             for lo, hi, nom in [(0.25, 0.75, 0.5), (0.1, 0.9, 0.8), (0.05, 0.95, 0.9), (0.025, 0.975, 0.95)]}
    return float(10 ** np.median(err)), cover


def blind_exposure(w):
    """The twin-blind filter only knows the orbit-AVERAGE visibility, not WHEN the shadow happens."""
    return np.full_like(w["e_iso"], w["e_iso"].mean()), np.full_like(w["e_beam"], w["e_beam"].mean())


def compare_detectors(flt, n, rng, alt, beta, w_early=W_EARLY, keep=False):
    """Three detectors, same false-alarm rate, same storms."""
    ev = draw_events(n, rng)
    test = simulate_windows(n, alt, beta, rng, True, ev, w_early)
    quiet = simulate_windows(n, alt, beta, rng, False)
    mq = B * quiet["e_iso"].mean()
    thr_aw = threshold_for(flt.run(quiet["N"], quiet["e_iso"], quiet["e_beam"])["p_alert"])
    out_aw = flt.run(test["N"], test["e_iso"], test["e_beam"])
    qi, qb = blind_exposure(quiet); ti, tb = blind_exposure(test)
    thr_bl = threshold_for(flt.run(quiet["N"], qi, qb)["p_alert"])
    out_bl = flt.run(test["N"], ti, tb)
    thr_nv = threshold_for(naive_score(quiet["N"], mq))
    sc_nv = naive_score(test["N"], mq)
    sc = {"aware": out_aw["p_alert"], "blind": out_bl["p_alert"], "naive": sc_nv}
    thr = {"aware": thr_aw, "blind": thr_bl, "naive": thr_nv}
    d = {k: analyse(sc[k], thr[k], test["onset_idx"], test["cross_idx"]) for k in sc}
    est = {"aware": estimation_scores(out_aw["q"], test["x"], test["onset_idx"]),
           "blind": estimation_scores(out_bl["q"], test["x"], test["onset_idx"])}
    sh0 = test["shadow"][np.arange(n), test["onset_idx"]]
    res = dict(d=d, est=est, sh0=sh0)
    if keep:
        res.update(test=test, quiet=quiet, out_aw=out_aw, out_bl=out_bl, sc=sc, thr=thr, mq=mq)
    return res


def summarise(res):
    out = {}
    for k, v in res["d"].items():
        out[k] = dict(median=float(np.median(v)), p90=float(np.quantile(v, 0.9)), caught2h=float(100 * np.mean(v <= 2)),
                      missed=float(100 * np.mean(v >= CAP_H)))
    for k in ("aware", "blind"):
        out[k]["err_factor"], cov = res["est"][k]
        out[k]["cov90"] = 100 * cov[0.9]
    return out


def evaluate_design(alt, beta, flt, rng, n_ev, n_q, ev):
    quiet = simulate_windows(n_q, alt, beta, rng, False)
    thr = threshold_for(flt.run(quiet["N"], quiet["e_iso"], quiet["e_beam"])["p_alert"])
    s = simulate_windows(n_ev, alt, beta, rng, True, ev)
    d = analyse(flt.run(s["N"], s["e_iso"], s["e_beam"])["p_alert"], thr, s["onset_idx"], s["cross_idx"])
    return float(np.median(d)), float(np.quantile(d, 0.9)), float(quiet["shadow"].mean())


def pick_event(res, which):
    d, sh0 = res["d"]["aware"], res["sh0"]
    if which == "typical":                       # storm whose twin-aware delay is closest to the median
        return int(np.argmin(np.abs(d - np.median(d))))
    pool = np.where(sh0)[0] if sh0.any() else np.arange(len(d))   # hard: slow storm that STARTS IN SHADOW
    return int(pool[np.argmin(np.abs(d[pool] - np.quantile(d[pool], 0.9)))])


# ----------------------------------------------------------------------------
# 4. PLOT FUNCTIONS
# ----------------------------------------------------------------------------
def tick_idx(flt, values=(0, 0.1, 1, 10, 100)):
    return [int(np.argmin(np.abs(flt.x - v))) for v in values], ["none" if v == 0 else f"{v:g}x" for v in values]


def plot_orbit_3d(ax, alt, beta, hours=8):
    t_s = np.arange(0, hours * 3600, 30.0)
    pos, _, _, sh = orbit_geometry(alt, beta, t_s)
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_surface(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="#c1440e", alpha=0.95, lw=0)
    th, xs = np.mgrid[0:2 * np.pi:30j, -4.0:0:6j]
    ax.plot_surface(xs, np.cos(th), np.sin(th), color=SHADOW, alpha=0.10, lw=0)
    ax.scatter(*pos[~sh].T, s=2, color="#f2a600"); ax.scatter(*pos[sh].T, s=3, color=INK)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_zlim(-3, 3); ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=18, azim=-62)
    ax.set_xlabel("toward Sun (R_Mars)"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title(f"Digital-twin orbit: {alt:.0f} km, beta = {beta:.0f} deg\n(dark = inside Mars' shadow)")


def plot_exposure(ax, alt, beta, hours=7):
    t_s = np.arange(0, hours * 3600, 60.0)
    _, ei, eb, sh = orbit_geometry(alt, beta, t_s)
    th = t_s / 3600
    ax.fill_between(th, 0, 1.05, where=sh, color=SHADOW, alpha=0.15, lw=0)
    ax.plot(th, ei, color=BLUE, lw=2, label="all-sky particles (Mars blocks part of the sky)")
    ax.plot(th, eb, color=ORANGE, lw=2, label="Sun-ward beam (zero in Mars' shadow)")
    ax.set_ylim(-0.05, 1.12); ax.set_xlabel("time (hours)"); ax.set_ylabel("how much the CubeSat can 'see'")
    ax.set_title("What the digital twin predicts about visibility")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)


def plot_counts(ax, win, k, lo_h, hi_h):
    t = win["t_h"]; m = (t >= lo_h) & (t <= hi_h)
    ax.bar(t[m], win["N"][k, m], width=DT_S / 3600, color=np.where(win["shadow"][k, m], "#444444", "#b0b0b0"))
    ax.set_ylabel("counts"); ax.set_xlim(lo_h, hi_h)
    ax.set_title("What the CubeSat actually measures (dark bars = in Mars' shadow)")


def plot_waterfall(ax, flt, post, win, k, lo_h, hi_h, title=None):
    t = win["t_h"]; m = (t >= lo_h) & (t <= hi_h); S = len(flt.x)
    ax.imshow(post[m].T, origin="lower", aspect="auto", cmap="Blues", norm=PowerNorm(0.4, vmin=0, vmax=1),
              extent=[t[m][0], t[m][-1], -0.5, S - 0.5], interpolation="nearest")
    xs = win["x"][k, m]
    yi = np.where(xs < flt.x[1], 0, np.interp(np.log10(np.maximum(xs, 1e-9)), np.log10(flt.x[1:]), np.arange(1, S)))
    ax.plot(t[m], yi, color=INK, lw=1.4, ls="--", label="true storm level (hidden)")
    ticks, labels = tick_idx(flt)
    ax.set_yticks(ticks); ax.set_yticklabels(labels); ax.grid(False)
    ax.axhline(int(np.argmin(np.abs(flt.x - X_ALERT))), color=ORANGE, lw=1, label=f"alert level ({X_ALERT:g}x)")
    ax.set_ylabel("storm strength\n(x background)"); ax.set_xlim(lo_h, hi_h)
    ax.set_title(title or "The filter's belief, updated every 10 min (darker = more probable)")
    ax.legend(loc="upper left", fontsize=8)


def plot_alert(ax, win, k, p_alert, thr, alarms, lo_h, hi_h):
    t = win["t_h"]; m = (t >= lo_h) & (t <= hi_h)
    ax.fill_between(t[m], 0, 1.02, where=win["shadow"][k, m], color=SHADOW, alpha=0.15, lw=0, label="in Mars' shadow")
    ax.plot(t[m], p_alert[k, m], color=BLUE, lw=1.8, label=f"P(storm > {X_ALERT:g}x background)")
    ax.axhline(thr, color=BLUE, lw=1, ls=":")
    on_h = win["ev"]["onset_h"][k]
    ax.axvline(on_h, color=INK, lw=1); ax.text(on_h, 1.03, " storm starts", fontsize=8, va="bottom")
    for yy, (name, (h, c, mk)) in zip((0.62, 0.45, 0.28), alarms.items()):
        if h is not None and lo_h <= h <= hi_h:
            ax.scatter([h], [yy], s=90, color=c, marker=mk, zorder=5, edgecolor="white", label=f"{name} alarm")
        else:
            ax.text(hi_h, yy, f"{name}: no alarm in view ", color=c, ha="right", va="center", fontsize=8)
    ax.set_ylim(0, 1.08); ax.set_xlim(lo_h, hi_h); ax.set_xlabel("time (hours)"); ax.set_ylabel("probability")
    ax.set_title("Alarm decision"); ax.legend(loc="center left", fontsize=8, bbox_to_anchor=(1.0, 0.5))


def plot_ecdf(ax, d):
    h = np.linspace(0, CAP_H, 300)
    for k in ("aware", "blind", "naive"):
        ax.plot(h, [np.mean(d[k] <= v) for v in h], color=COL[k], lw=2, ls=LS[k],
                label=f"{NAMES[k]} (median {np.median(d[k]):.2f} h)")
    ax.set_xlim(0, 8); ax.set_ylim(0, 1.02)
    ax.set_xlabel("hours between the storm crossing the alert level and the alarm"); ax.set_ylabel("share of storms caught")
    ax.set_title("Same false-alarm rate: who is faster?"); ax.legend(loc="lower right", fontsize=8)


def plot_split(ax, res):
    """Does it matter whether the storm STARTS while the CubeSat is in shadow?"""
    groups = [("starts in shadow", res["sh0"]), ("starts in sunlight", ~res["sh0"])]
    w = 0.25
    for gi, (gname, mask) in enumerate(groups):
        for ki, k in enumerate(("aware", "blind", "naive")):
            v = res["d"][k][mask]
            if len(v) == 0:
                continue
            xpos = gi + (ki - 1) * w
            ax.bar(xpos, np.median(v), width=w * 0.9, color=COL[k], label=NAMES[k] if gi == 0 else None)
            ax.scatter([xpos], [np.quantile(v, 0.9)], marker="D", s=22, color=INK, zorder=5,
                       label="90th percentile (slow cases)" if (gi == 0 and ki == 0) else None)
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"{g} (n={int(m.sum())})" for g, m in groups])
    ax.set_ylabel("hours to alarm (bar = median)"); ax.set_title("Where does the twin matter?")
    ax.legend(fontsize=8, loc="upper left")


def plot_heatmap(ax, alts, betas, M, title, cmap, fmt, vmin=None, vmax=None):
    vmin = float(np.min(M)) if vmin is None else vmin
    vmax = float(np.max(M)) if vmax is None else vmax
    ax.pcolormesh(np.arange(len(betas) + 1), np.arange(len(alts) + 1), M, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(len(alts)):
        for j in range(len(betas)):
            ax.text(j + 0.5, i + 0.5, fmt.format(M[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if (M[i, j] - vmin) > 0.6 * (vmax - vmin) else INK)
    ax.set_xticks(np.arange(len(betas)) + 0.5); ax.set_xticklabels([f"{b:.0f}" for b in betas])
    ax.set_yticks(np.arange(len(alts)) + 0.5); ax.set_yticklabels([f"{a:.0f}" for a in alts])
    ax.set_xlabel("beta angle (deg): 0 = Sun in orbit plane, 90 = dawn-dusk"); ax.set_ylabel("orbit altitude (km)")
    ax.set_title(title); ax.grid(False)


def plot_calibration(ax, cov_aware, cov_blind):
    ax.plot([0.4, 1], [0.4, 1], color=MUTED, ls="--", lw=1, label="perfectly honest")
    for cov, k in [(cov_aware, "aware"), (cov_blind, "blind")]:
        ax.plot(list(cov.keys()), list(cov.values()), color=COL[k], lw=2, ls=LS[k], marker="o", ms=5, label=NAMES[k])
    ax.set_xlabel("probability the filter claims (interval size)"); ax.set_ylabel("how often the true storm level was inside")
    ax.set_title("Are the error bars honest during storms?"); ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(0.4, 1.0); ax.set_ylim(0.2, 1.02)


def plot_sweep(ax, rows):
    ax.axhline(90, color=MUTED, ls="--", lw=1, label="claimed 90%")
    ax.plot(rows[:, 0], rows[:, 3], color=BLUE, lw=2, marker="o", label=NAMES["aware"])
    ax.plot(rows[:, 0], rows[:, 4], color=GREEN, lw=2, ls="--", marker="s", label=NAMES["blind"])
    ax.set_xlabel("all-direction share of particles EARLY in the storm\n(0 = pure Sun-ward beam, 0.8 = already scattered)")
    ax.set_ylabel("90% interval: % of time truth inside"); ax.set_title("How much does shadow knowledge matter?")
    ax.set_ylim(75, 100); ax.legend(loc="lower right", fontsize=8)


def plot_learning(ax, sigmas, epss, ll_grid, best):
    ax.pcolormesh(np.arange(len(epss) + 1), np.arange(len(sigmas) + 1), ll_grid, cmap="Blues")
    for i in range(len(sigmas)):
        for j in range(len(epss)):
            ax.text(j + 0.5, i + 0.5, f"{ll_grid[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if ll_grid[i, j] > np.nanmean(ll_grid) else INK)
    ax.scatter([best[1] + 0.5], [best[0] + 0.5], marker="s", s=450, facecolor="none", edgecolor=ORANGE, lw=2)
    ax.set_xticks(np.arange(len(epss)) + 0.5); ax.set_xticklabels([f"{e:g}" for e in epss])
    ax.set_yticks(np.arange(len(sigmas)) + 0.5); ax.set_yticklabels([f"{s:g}" for s in sigmas])
    ax.set_xlabel("chance of a sudden jump per step"); ax.set_ylabel("how fast levels drift (steps)")
    ax.set_title("Learning the filter's settings from data"); ax.grid(False)


def plot_seed_dots(ax, runs):
    """Same experiment repeated with different random seeds: is the result stable?"""
    rng = np.random.default_rng(0)
    for i, k in enumerate(("aware", "blind", "naive")):
        vals = np.array([r[k]["caught2h"] for r in runs])
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(vals)), vals, color=COL[k], s=40, zorder=4)
        ax.hlines(vals.mean(), i - 0.25, i + 0.25, color=INK, lw=2)
        ax.text(i, vals.max() + 1.5, f"{vals.mean():.0f}%", ha="center", fontsize=9)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels([NAMES[k].replace(" ", "\n", 1) for k in ("aware", "blind", "naive")])
    ax.set_ylabel("% of storms caught within 2 h"); ax.set_ylim(0, 105)
    ax.set_title(f"Stable across {len(runs)} random seeds? (dot = one seed)")


# ----------------------------------------------------------------------------
# 5. SIMULATIONS IN GIF
# ----------------------------------------------------------------------------
def make_belief_gif(path, flt, wk, post, alt, beta):
    """GIF 1: CubeSat orbiting Mars, the filter's probability bars, and the counts arriving."""
    on = int(wk["onset_idx"][0]); frames = np.arange(on - 12, on + 108, 2)
    fig = plt.figure(figsize=(12.5, 5.6))
    gs = GridSpec(2, 2, width_ratios=[1, 1.5], height_ratios=[1.6, 1], wspace=0.22, hspace=0.45)
    axo, axp, axc = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    axo.add_patch(Circle((0, 0), 1, color="#c1440e", zorder=3)); axo.add_patch(Rectangle((-4.5, -1), 4.5, 2, color=SHADOW, alpha=0.18, zorder=1))
    axo.text(-4.3, 1.15, "Mars' shadow", color=MUTED, fontsize=9)
    axo.annotate("Sun", xy=(4.8, 0), xytext=(3.2, 0), arrowprops=dict(arrowstyle="->"), va="center")
    axo.set_xlim(-4.6, 5.2); axo.set_ylim(-3.2, 3.2); axo.set_aspect("equal"); axo.set_title("Virtual CubeSat (top view)")
    axo.set_xlabel("toward the Sun (R_Mars)"); axo.set_ylabel("y (R_Mars)")
    trail, = axo.plot([], [], color="#9a9a9a", lw=1)
    dot = axo.scatter([], [], s=80, zorder=5, edgecolor="white", color="#f2a600")
    S = len(flt.x); bars = axp.bar(np.arange(S), np.zeros(S), color=BLUE, width=0.9)
    ticks, labels = tick_idx(flt); ai = int(np.argmin(np.abs(flt.x - X_ALERT)))
    axp.set_xticks(ticks); axp.set_xticklabels(labels); axp.set_ylim(0, 1.0)
    axp.set_xlabel("storm strength (x background)"); axp.set_ylabel("probability"); axp.set_title("What the filter believes right now")
    axp.axvline(ai, color=ORANGE, lw=1.2); axp.text(ai + 1, 0.92, "alert level", color=ORANGE, fontsize=9)
    truth = axp.axvline(0, color=INK, ls="--", lw=1.2)
    txt = axp.text(0.02, 0.96, "", transform=axp.transAxes, ha="left", va="top", fontsize=10)
    t_h = wk["t_h"]; lo, hi = t_h[frames[0]], t_h[frames[-1]]
    axc.set_xlim(lo, hi); axc.set_ylim(0, max(wk["N"][0, frames[0]:frames[-1] + 1].max() * 1.15, 3))
    axc.set_xlabel("time (hours)"); axc.set_ylabel("counts / 10 min")

    def tidx(xv):
        return 0 if xv < flt.x[1] else float(np.interp(np.log10(xv), np.log10(flt.x[1:]), np.arange(1, S)))

    def update(i):
        k = frames[i]
        for b, h in zip(bars, post[k]):
            b.set_height(h)
        truth.set_xdata([tidx(wk["x"][0, k])] * 2)
        txt.set_text(f"hours since storm start: {(k - on) / 6:+.1f}\ncounts this bin: {wk['N'][0, k]}\n"
                     f"P(storm above alert) = {post[k][flt.alert_states].sum():.2f}\n{'IN MARS SHADOW' if wk['shadow'][0, k] else 'sunlit'}")
        kk = np.arange(max(0, k - 12), k + 1)
        pos, *_ = orbit_geometry(alt, beta, kk * DT_S, wk["phase"][0])
        trail.set_data(pos[:, 0], pos[:, 1]); dot.set_offsets([[pos[-1, 0], pos[-1, 1]]])
        dot.set_color(INK if wk["shadow"][0, k] else "#f2a600")
        axc.clear(); axc.grid(True, color=GRID)
        s = np.arange(frames[0], k + 1)
        axc.bar(t_h[s], wk["N"][0, s], width=DT_S / 3600, color=np.where(wk["shadow"][0, s], "#444444", "#f2a600"))
        axc.set_xlim(lo, hi); axc.set_ylim(0, max(wk["N"][0, frames[0]:frames[-1] + 1].max() * 1.15, 3))
        axc.set_xlabel("time (hours)  [dark = in shadow]"); axc.set_ylabel("counts / 10 min")

    FuncAnimation(fig, update, frames=len(frames), blit=False).save(path, writer=PillowWriter(fps=6), dpi=75)
    plt.close(fig)


def make_race_gif(path, flt, wk, res, k_all, alarms_idx):
    """GIF 2: the 'alarm race': the three detectors light up as time passes."""
    on = int(wk["onset_idx"][0]); frames = np.arange(on - 12, on + 120, 2); t_h = wk["t_h"]
    q = {lv: res["out_aw"]["q"][lv][k_all] for lv in (0.05, 0.5, 0.95)}
    fig = plt.figure(figsize=(12, 6.4))
    gs = GridSpec(3, 1, height_ratios=[2.2, 1, 0.9], hspace=0.5)
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharex=None), fig.add_subplot(gs[2])
    lo, hi = t_h[frames[0]], t_h[frames[-1]]
    ax1.set_xlim(lo, hi); ax1.set_yscale("log"); ax1.set_ylim(0.1, 40)
    ax1.plot(t_h[frames[0]:frames[-1] + 1], np.maximum(wk["x"][0, frames[0]:frames[-1] + 1], 0.03), color="#d0d0d0", lw=1)
    ax1.axhline(X_ALERT, color=ORANGE, lw=1, ls=":"); ax1.text(lo, X_ALERT * 1.08, "alert level", color=ORANGE, fontsize=8)
    ax1.set_ylabel("storm strength (x background)"); ax1.set_title("The alarm race: three detectors, same false-alarm rate, same data")
    ln_t, = ax1.plot([], [], color=INK, lw=2, label="true storm (hidden)")
    ln_m, = ax1.plot([], [], color=BLUE, lw=2, label="twin-aware estimate")
    band = [None]; ax1.legend(loc="upper right", fontsize=8)
    ax2.set_xlim(lo, hi); ax2.set_ylabel("counts"); ax2.set_ylim(0, max(wk["N"][0, frames[0]:frames[-1] + 1].max() * 1.15, 3))
    ax2.set_xlabel("time (hours)")
    ax3.axis("off"); ax3.set_xlim(0, 3); ax3.set_ylim(0, 1)
    boxes = {}
    for i, kd in enumerate(("aware", "blind", "naive")):
        r = Rectangle((i + 0.03, 0.08), 0.94, 0.8, facecolor="#f0f0f0", edgecolor="#bdbdbd"); ax3.add_patch(r)
        tx = ax3.text(i + 0.5, 0.48, "", ha="center", va="center", fontsize=9)
        boxes[kd] = (r, tx)

    def update(i):
        k = frames[i]; s = np.arange(frames[0], k + 1)
        ln_t.set_data(t_h[s], np.maximum(wk["x"][0, s], 0.03)); ln_m.set_data(t_h[s], np.maximum(q[0.5][s], 0.03))
        if band[0] is not None:
            band[0].remove()
        band[0] = ax1.fill_between(t_h[s], np.maximum(q[0.05][s], 0.03), np.maximum(q[0.95][s], 0.03), color=BLUE, alpha=0.2, lw=0)
        ax2.clear(); ax2.grid(True, color=GRID)
        ax2.bar(t_h[s], wk["N"][0, s], width=DT_S / 3600, color=np.where(wk["shadow"][0, s], "#444444", "#f2a600"))
        ax2.set_xlim(lo, hi); ax2.set_ylim(0, max(wk["N"][0, frames[0]:frames[-1] + 1].max() * 1.15, 3))
        ax2.set_ylabel("counts"); ax2.set_xlabel("time (hours)   [dark = in Mars' shadow]")
        for kd, (r, tx) in boxes.items():
            a = alarms_idx[kd]
            if a is not None and a <= k:
                r.set_facecolor(COL[kd]); tx.set_color("white")
                tx.set_text(f"{NAMES[kd]}\nALARM  {(a - wk['cross_idx'][0]) / 6:+.1f} h after crossing")
            else:
                r.set_facecolor("#f0f0f0"); tx.set_color(INK); tx.set_text(f"{NAMES[kd]}\nmonitoring ...")

    FuncAnimation(fig, update, frames=len(frames), blit=False).save(path, writer=PillowWriter(fps=6), dpi=75)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 6. HONEST, AUTO-WRITTEN RESULTS FILE
# ----------------------------------------------------------------------------
def ms(vals):
    v = np.array(vals, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def write_results(path, runs, prim, sweep, d_med, d_p90, shad, meta):
    R = len(runs)
    g = lambda det, key: ms([r[det][key] for r in runs])
    L = [f"# SEP-Sentinel results (written automatically by sep_sentinel.py)\n",
         f"All data are simulated. Mean +/- standard deviation over {R} random seeds, {meta['n']} storms per seed, "
         f"reference orbit {meta['alt']:.0f} km / beta {meta['beta']:.0f} deg. Every alarm is tuned to the same false-alarm rate "
         f"({int(FALSE_ALARM * 100)}% of storm-free 4-day windows).\n",
         "| Detector | Caught within 2 h (%) | Median delay (h) | Slow-case delay, 90th pct (h) | Missed (%) |", "|---|---|---|---|---|"]
    for k in ("aware", "blind", "naive"):
        c, m, p, mi = g(k, "caught2h"), g(k, "median"), g(k, "p90"), g(k, "missed")
        L.append(f"| {NAMES[k]} | {c[0]:.0f} +/- {c[1]:.0f} | {m[0]:.2f} +/- {m[1]:.2f} | {p[0]:.1f} +/- {p[1]:.1f} | {mi[0]:.1f} +/- {mi[1]:.1f} |")
    L += ["", "| Estimate quality while a storm is on | Twin-aware | Twin-blind |", "|---|---|---|"]
    ea, eb, ca, cb = g("aware", "err_factor"), g("blind", "err_factor"), g("aware", "cov90"), g("blind", "cov90")
    L += [f"| Typical error of storm strength (1.00x = perfect) | {ea[0]:.2f}x +/- {ea[1]:.2f} | {eb[0]:.2f}x +/- {eb[1]:.2f} |",
          f"| Claimed 90% interval contains the truth (%) | {ca[0]:.0f} +/- {ca[1]:.0f} | {cb[0]:.0f} +/- {cb[1]:.0f} |", "", "## What the numbers do and do not say", ""]
    a2, n2, b2 = g("aware", "caught2h"), g("naive", "caught2h"), g("blind", "caught2h")
    diff = a2[0] - n2[0]
    stable = "consistently across seeds" if diff > 2 * max(a2[1], n2[1]) else "but the gap is not clearly larger than the seed-to-seed spread"
    L.append(f"- **Bayesian filter vs count threshold:** the twin-aware filter caught {a2[0]:.0f}% of storms within 2 h versus {n2[0]:.0f}% "
             f"for the count threshold ({diff:+.0f} points), {stable}.")
    dtw, dcov = a2[0] - b2[0], ca[0] - cb[0]
    clear = (abs(dtw) > 2 * max(a2[1], b2[1]) and abs(dtw) >= 2) or (abs(dcov) > 2 * max(ca[1], cb[1]) and abs(dcov) >= 2)
    L.append(f"- **Does the twin's shadow knowledge help?** Twin-aware minus twin-blind: {dtw:+.1f} points of storms caught within 2 h and "
             f"{dcov:+.1f} points of interval coverage. "
             + ("This difference is larger than the seed-to-seed spread and at least 2 points." if clear else "This is too small to separate from seed-to-seed noise (or under 2 points), so **no clear benefit was found** in this setup."))
    L.append(f"- **Honesty of the error bars:** a claimed 90% interval contained the true storm level {ca[0]:.0f}% of the time (twin-aware).")
    sh = prim["sh0"]
    for name, mask in (("start in shadow", sh), ("start in sunlight", ~sh)):
        if mask.sum() > 5:
            L.append(f"- Storms that {name} (n={int(mask.sum())}, first seed): median delay aware {np.median(prim['d']['aware'][mask]):.2f} h, "
                     f"blind {np.median(prim['d']['blind'][mask]):.2f} h, naive {np.median(prim['d']['naive'][mask]):.2f} h.")
    L.append(f"- **Orbit design:** across {d_med.size} designs, median delay ranged {d_med.min():.2f}-{d_med.max():.2f} h and shadow share "
             f"{100 * shad.min():.0f}-{100 * shad.max():.0f}% (the shadow share is an eclipse number; no thermal model is simulated here).")
    L.append(f"- **Beam-share sweep:** when the early storm is a pure beam, twin-aware 90% coverage is {sweep[-1, 3]:.0f}% versus "
             f"{sweep[-1, 4]:.0f}% for twin-blind (first seed, {meta['n_sweep']} storms per point).")
    L += ["", "## Limits", "",
          "- Synthetic storms and a simplified detector: one energy channel, constant cosmic-ray background, no detector response.",
          "- Beam assumed to arrive exactly along the Sun line; circular orbits only; one planet-shadow model (cylinder).",
          "- The filter has a deliberately imperfect model (fixed 50/50 beam mix) because the simulated truth changes the mix over time.",
          "- The filter has two learned settings; this is Bayesian filtering with fitted hyper-parameters, not a deep-learning model.",
          "- Nothing here has been tested on real spacecraft data."]
    open(path, "w").write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------
# 7. MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--quick", action="store_true", help="small sample sizes for a fast test")
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    n_main, R, n_sweep, n_des_ev, n_des_q = (60, 2, 40, 15, 30) if args.quick else (300, 5, 150, 40, 80)
    ALT, BETA = 500.0, 20.0
    rng = np.random.default_rng(args.seed)
    print(f"Reference orbit {ALT:.0f} km, beta {BETA:.0f} deg, period {orbit_period_h(ALT):.2f} h")

    # A) learn the two filter settings by maximising predictive likelihood (the "machine learning" step)
    print("A) learning filter settings ...")
    train = simulate_windows(15 if args.quick else 40, ALT, BETA, rng)
    sigmas, epss = [0.7, 1.5, 3.0], [1e-4, 1e-3, 1e-2, 5e-2]
    ll_grid = np.array([[BayesFilter(sigma=s_, eps=e_).run(train["N"], train["e_iso"], train["e_beam"])["ll"].mean()
                         for e_ in epss] for s_ in sigmas])
    bi = np.unravel_index(np.argmax(ll_grid), ll_grid.shape)
    flt = BayesFilter(sigma=sigmas[bi[0]], eps=epss[bi[1]])
    print(f"   best sigma={sigmas[bi[0]]}, eps={epss[bi[1]]}")

    # B) the main comparison, repeated over several seeds
    print(f"B) comparing detectors over {R} seeds ...")
    prim = compare_detectors(flt, n_main, np.random.default_rng(args.seed + 100), ALT, BETA, keep=True)
    runs = [summarise(prim)]
    for i in range(1, R):
        runs.append(summarise(compare_detectors(flt, n_main, np.random.default_rng(args.seed + 100 + i), ALT, BETA)))
    for k in ("aware", "blind", "naive"):
        print(f"   {NAMES[k]:22s} caught<=2h per seed: {[round(r[k]['caught2h']) for r in runs]}")

    # C) sensitivity: how beam-like is the early storm?
    print("C) sensitivity sweep ...")
    sweep = []
    for w in (0.8, 0.5, 0.3, 0.1, 0.0):
        r_ = compare_detectors(flt, n_sweep, np.random.default_rng(args.seed + 300), ALT, BETA, w_early=w)
        sweep.append((w, r_["est"]["aware"][0], r_["est"]["blind"][0], 100 * r_["est"]["aware"][1][0.9], 100 * r_["est"]["blind"][1][0.9]))
    sweep = np.array(sweep)

    # D) orbit design study
    print("D) mapping orbit designs (slowest step) ...")
    alts, betas = [300, 600, 1000, 1500, 2500, 4000, 6000, 9000], [0, 15, 30, 45, 60, 75, 90]
    if args.quick:
        alts, betas = [300, 1000, 4000, 9000], [0, 45, 90]
    d_med, d_p90, shad = (np.zeros((len(alts), len(betas))) for _ in range(3))
    ev_design = draw_events(n_des_ev, np.random.default_rng(args.seed + 500))
    rng_d = np.random.default_rng(args.seed + 501)
    for i, a in enumerate(alts):
        for j, b in enumerate(betas):
            d_med[i, j], d_p90[i, j], shad[i, j] = evaluate_design(a, b, flt, rng_d, n_des_ev, n_des_q, ev_design)
        print(f"   altitude {a} km done")

    # E) figures
    print("E) drawing figures ...")
    test, t_h = prim["test"], prim["test"]["t_h"]
    picks = {"typical": pick_event(prim, "typical"), "hard": pick_event(prim, "hard")}
    info = {}
    for name, k in picks.items():
        wk = take(test, k)
        po = flt.run(wk["N"], wk["e_iso"], wk["e_beam"], keep_post=True)["post"][0]
        pb = flt.run(wk["N"], *blind_exposure(wk), keep_post=True)["post"][0]
        al_idx = {kd: (None if alarm_time(prim["sc"][kd][k], prim["thr"][kd], wk["onset_idx"][0], t_h) is None
                       else int(round(alarm_time(prim["sc"][kd][k], prim["thr"][kd], wk["onset_idx"][0], t_h) * 3600 / DT_S)))
                  for kd in ("aware", "blind", "naive")}
        info[name] = dict(k=k, wk=wk, post=po, post_b=pb, al_idx=al_idx,
                          alarms={NAMES[kd]: (None if al_idx[kd] is None else float(t_h[al_idx[kd]]), COL[kd], mk)
                                  for kd, mk in zip(("aware", "blind", "naive"), ("v", "s", "D"))})

    fig = plt.figure(figsize=(13, 5.4))
    plot_orbit_3d(fig.add_subplot(1, 2, 1, projection="3d"), ALT, BETA); plot_exposure(fig.add_subplot(1, 2, 2), ALT, BETA)
    fig.tight_layout(); fig.savefig(f"{args.out}/01_digital_twin_geometry.png"); plt.close(fig)

    def storm_fig(path, nm, label):
        I = info[nm]; wk = I["wk"]; on_h = wk["ev"]["onset_h"][0]; lo_h, hi_h = on_h - 6, on_h + 30
        fig = plt.figure(figsize=(13, 11.5)); gs = GridSpec(4, 1, height_ratios=[0.9, 1.5, 1.5, 1.2], hspace=0.55)
        a1 = fig.add_subplot(gs[0]); plot_counts(a1, wk, 0, lo_h, hi_h)
        a2 = fig.add_subplot(gs[1], sharex=a1); plot_waterfall(a2, flt, I["post"], wk, 0, lo_h, hi_h, title="Belief WITH the digital twin (knows when Mars' shadow cuts the signal)")
        a3 = fig.add_subplot(gs[2], sharex=a1); plot_waterfall(a3, flt, I["post_b"], wk, 0, lo_h, hi_h, title="Belief WITHOUT the twin (same data, sees only average visibility)")
        a4 = fig.add_subplot(gs[3], sharex=a1); plot_alert(a4, wk, 0, prim["out_aw"]["p_alert"][I["k"]][None, :], prim["thr"]["aware"], I["alarms"], lo_h, hi_h)
        fig.suptitle(label, x=0.01, y=0.995, ha="left", fontsize=12, fontweight="bold")
        fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    storm_fig(f"{args.out}/02_typical_storm.png", "typical", "TYPICAL storm: the one whose twin-aware delay is closest to the median (chosen by rule, not by looks)")
    storm_fig(f"{args.out}/03_hard_storm.png", "hard", "HARD storm: starts while the CubeSat is in Mars' shadow, slow case near the 90th-percentile delay")

    fig, axs = plt.subplots(1, 2, figsize=(14, 5)); plot_ecdf(axs[0], prim["d"]); plot_split(axs[1], prim)
    fig.tight_layout(); fig.savefig(f"{args.out}/04_alarm_speed.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(19, 5.6))
    plot_heatmap(axs[0], alts, betas, d_med, "Median hours to alarm (lower = faster)", "Blues", "{:.1f}")
    plot_heatmap(axs[1], alts, betas, d_p90, "Slow-case hours to alarm (90th percentile)", "Blues", "{:.1f}")
    plot_heatmap(axs[2], alts, betas, 100 * shad, "Share of time in Mars' shadow (%)", "Greys", "{:.0f}", vmin=0, vmax=60)
    fig.tight_layout(); fig.savefig(f"{args.out}/05_orbit_design_map.png"); plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    plot_calibration(axs[0, 0], prim["est"]["aware"][1], prim["est"]["blind"][1]); plot_sweep(axs[0, 1], sweep)
    plot_seed_dots(axs[1, 0], runs); plot_learning(axs[1, 1], sigmas, epss, ll_grid, bi)
    fig.tight_layout(); fig.savefig(f"{args.out}/06_scorecard.png"); plt.close(fig)

    fig = plt.figure(figsize=(17, 10.5)); gs = GridSpec(2, 3, height_ratios=[1.15, 1], hspace=0.4, wspace=0.28)
    plot_orbit_3d(fig.add_subplot(gs[0, 0], projection="3d"), ALT, BETA)
    sub = gs[0, 1:].subgridspec(2, 1, hspace=0.45); I = info["typical"]; wk = I["wk"]
    lo_h, hi_h = wk["ev"]["onset_h"][0] - 6, wk["ev"]["onset_h"][0] + 30
    axa = fig.add_subplot(sub[0]); plot_waterfall(axa, flt, I["post"], wk, 0, lo_h, hi_h, title="Typical storm: belief WITH the digital twin")
    axb = fig.add_subplot(sub[1], sharex=axa); plot_waterfall(axb, flt, I["post_b"], wk, 0, lo_h, hi_h, title="Same data: belief WITHOUT the twin"); axb.set_xlabel("time (hours)")
    plot_ecdf(fig.add_subplot(gs[1, 0]), prim["d"])
    plot_heatmap(fig.add_subplot(gs[1, 1]), alts, betas, d_med, "Orbit design: median hours to alarm", "Blues", "{:.1f}")
    plot_seed_dots(fig.add_subplot(gs[1, 2]), runs)
    A, Bn, N_ = ms([r["aware"]["caught2h"] for r in runs])[0], ms([r["blind"]["caught2h"] for r in runs])[0], ms([r["naive"]["caught2h"] for r in runs])[0]
    cv = ms([r["aware"]["cov90"] for r in runs])[0]
    fig.suptitle(f"SEP-Sentinel  |  caught within 2 h (mean of {R} seeds): twin-aware {A:.0f}%, twin-blind {Bn:.0f}%, count threshold {N_:.0f}%"
                 f"  |  claimed 90% intervals contain truth {cv:.0f}%  |  simulated data", x=0.01, y=0.985, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(f"{args.out}/07_dashboard.png", bbox_inches="tight"); plt.close(fig)

    # F) data export + auto-written results
    ids = np.arange(n_main)
    np.savetxt(f"{args.out}/delays_per_storm.csv",
               np.column_stack([ids, test["ev"]["onset_h"], test["ev"]["amp"], prim["sh0"].astype(int), prim["d"]["aware"], prim["d"]["blind"], prim["d"]["naive"]]),
               delimiter=",", fmt="%.3f", header="storm_id,onset_h,peak_x,starts_in_shadow,delay_aware_h,delay_blind_h,delay_naive_h", comments="")
    k = picks["typical"]; q = prim["out_aw"]["q"]
    np.savetxt(f"{args.out}/typical_storm.csv",
               np.column_stack([t_h, test["N"][k], test["x"][k], q[0.5][k], q[0.05][k], q[0.95][k], prim["out_aw"]["p_alert"][k], test["shadow"][k].astype(int)]),
               delimiter=",", fmt="%.4f", header="time_h,counts,true_storm_x,aware_median_x,aware_5pct_x,aware_95pct_x,p_alert,in_shadow", comments="")
    meta = dict(n=n_main, alt=ALT, beta=BETA, n_sweep=n_sweep)
    write_results(f"{args.out}/RESULTS.md", runs, prim, sweep, d_med, d_p90, shad, meta)
    json.dump(dict(reference_orbit=dict(alt_km=ALT, beta_deg=BETA), seeds=R, learned_filter=dict(sigma=sigmas[bi[0]], eps=epss[bi[1]]),
                   per_seed=runs, sweep=sweep.round(3).tolist(),
                   design_map=dict(altitudes_km=alts, betas_deg=betas, median_delay_h=d_med.round(2).tolist(),
                                   p90_delay_h=d_p90.round(2).tolist(), shadow_fraction=shad.round(3).tolist())),
              open(f"{args.out}/metrics.json", "w"), indent=2)

    # G) simulations
    if not args.no_gif:
        print("F) rendering animations (about a minute) ...")
        I = info["typical"]
        make_belief_gif(f"{args.out}/08_belief_animation.gif", flt, I["wk"], I["post"], ALT, BETA)
        make_race_gif(f"{args.out}/09_alarm_race.gif", flt, I["wk"], prim, I["k"], I["al_idx"])
    print(f"Done in {time.time() - t0:.0f} s. Results in ./{args.out}/  (numbers: {args.out}/RESULTS.md)")


if __name__ == "__main__":
    main()
