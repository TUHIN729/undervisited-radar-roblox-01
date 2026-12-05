#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [game ids]} to /output/<id>.out.
A game breaks out when its visits at the snapshot plus its visits over
the next 30 days reach 100,000.  Only games under 25,000 visits are
eligible, at most 10 picks, likeliest first.

Method (fitted on the 12 public practice snapshots):
  1. Per game, a robust log-linear trend of daily visits (Theil-Sen slope,
     median-anchored level) with an explicit end-spike check: a flat
     baseline that jumps in the last 3 days is a spike that fades, not
     growth, so the spike days are dropped from the fit.
  2. A 30-day projection: the recent level grown at the measured slope,
     damped by a quality-dependent persistence factor (favorites share and
     session length are the staying-power proxies).  Young launches get a
     capped growth allowance and their level is taken as the mean of the
     observed days, never extrapolated from a 2-point slope.
  3. Coverage = projected 30-day visits / (100000 - visits).  Coverage
     plus level, noise, quality, age, data amount and the week's platform
     drift feed a small logistic model that estimates each game's
     breakout probability.
  4. List length is chosen by expected nDCG: the number of picks that
     maximises the expected score under a Poisson model of how many games
     break out, mixed with the chance the week is dead (no breakout at
     all).  In a dead-looking week the answer is the empty list, which is
     the only passing answer there; in a viral week all 10 slots are used.

Pure standard library, deterministic, no network, no randomness.
"""

import json
import math
import os
import statistics
import sys

VISIT_TARGET = 100000
ELIGIBLE_MAX = 25000
MAX_PICKS = 10
FORECAST_DAYS = 30

# --- forecaster constants (fitted on the public practice snapshots) ---
SHRINK_K = 3.0        # slope shrinkage for few observed days: m / (m + k)
FAV_REF = 0.05         # reference favorites/visits ratio
SESS_REF = 13.0        # reference average session length (minutes)
K0 = 0.42              # base growth-persistence factor
K1 = 0.18              # quality sensitivity of the persistence factor
K_SCALE = 1.0
K_MIN = 0.15
K_MAX = 0.75
S_CAP = 0.16           # cap on the effective daily growth rate
YOUNG_AGE = 7          # games this young get the launch treatment
LAUNCH_S = 0.06        # launch growth allowance for rising young games
LAUNCH_CAP = 0.08
YOUNG_S_CAP = 0.06     # cap on the effective rate for young games
YOUNG_FADE = 0.6       # flat/declining young launches fade to this share
SPIKE_RATIO = 3.5      # last-3-days mean vs earlier median that marks a spike

# --- logistic breakout model (fitted on the 12 practice snapshots) ---
# Features, in order: log coverage, log(#nonzero days + 1), residual rms,
# log quality, log recent level, log age, week drift, effective slope,
# young flag (<= 7 nonzero days).
LOGIT_W = [0.73885, -0.277587, -0.654952, 0.371477, 0.301455,
           -0.042485, 0.448055, 0.543873, -0.348696]
LOGIT_B = -4.782464
LOGIT_MU = [-2.475809, 2.46681, 0.225055, -0.18179, 0.082092,
            3.651685, 1.085661, 0.009501, 0.165161]
LOGIT_SD = [0.797716, 0.510765, 0.215605, 1.04175, 1.360748,
            1.480906, 0.160719, 0.017968, 0.371326]

DISCOUNT = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _theil_sen(xs, ys):
    """Median pairwise slope: robust to a minority of spike days."""
    slopes = []
    for a in range(len(xs)):
        for b in range(a + 1, len(xs)):
            slopes.append((ys[b] - ys[a]) / (xs[b] - xs[a]))
    slopes.sort()
    return slopes[len(slopes) // 2] if slopes else 0.0


def _logistic(z):
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def analyze(game):
    """Trend, level and projected 30-day coverage for one eligible game."""
    dv = game.get("daily_visits") or []
    n = len(dv)
    nz = [i for i, v in enumerate(dv) if v and v > 0]
    m = len(nz)
    if m == 0:
        return None
    age = int(game.get("days_since_release") or 1)
    visits = int(game.get("visits") or 0)

    # End-spike check: a flat baseline that jumps in the last 3 days is a
    # spike that fades within days, not growth.  Drop those days.
    spike = 0
    fit_nz = nz
    if m >= 7:
        earlier = [dv[i] for i in nz[:-3]]
        if len(earlier) >= 4:
            base_med = statistics.median(earlier)
            last3 = sum(dv[-3:]) / 3.0
            if base_med > 0 and last3 > SPIKE_RATIO * base_med:
                spike = 1
                fit_nz = nz[:-3]

    logs = {i: math.log(dv[i]) for i in fit_nz}
    fm = len(fit_nz)
    if fm >= 3:
        slope = _theil_sen(fit_nz, [logs[i] for i in fit_nz])
    elif fm == 2:
        slope = (logs[fit_nz[1]] - logs[fit_nz[0]]) / (fit_nz[1] - fit_nz[0])
    else:
        slope = 0.0

    # Shrink the slope toward 0 when few days are observed, then anchor the
    # level at the most recent observed day using the shrunk slope, so a
    # steep 2-point slope can never explode the intercept.
    shrink = fm / (fm + SHRINK_K)
    slope_shrunk = slope * shrink
    last_nz = fit_nz[-1]
    recent = fit_nz[-min(5, fm):]
    intercept = statistics.median([logs[i] - slope_shrunk * i for i in recent])
    base = math.exp(intercept + slope_shrunk * last_nz)
    if fm >= 3:
        rms = math.sqrt(sum((logs[i] - (intercept + slope_shrunk * i)) ** 2
                            for i in fit_nz) / fm)
    else:
        rms = 0.0

    fav = (game.get("favorites") or 0) / visits if visits > 0 else 0.0
    sess = float(game.get("avg_session_min") or 0.0)
    quality = (fav / FAV_REF) * (sess / SESS_REF)
    k = K0 + K1 * _clamp(math.log(max(quality, 0.05)) / K_SCALE, -1.0, 1.0)
    k = _clamp(k, K_MIN, K_MAX)

    if age <= YOUNG_AGE and fm <= 7:
        # Young launch: level is the mean of the days seen (a launch peak
        # fades, it is not a stable baseline); a 2-point slope is noise.
        base = sum(dv[i] for i in fit_nz) / fm
        slope_use = 0.0 if fm <= 2 else max(0.0, slope_shrunk)
        eff = min(S_CAP, slope_use * k)
        if slope_use > 0.02:
            launch = LAUNCH_S * (0.5 + 0.5 * min(quality, 2.0) / 2.0)
            eff = max(eff, min(LAUNCH_CAP, launch))
        eff = min(eff, YOUNG_S_CAP)
        if slope_use <= 0.001:
            base *= YOUNG_FADE
    else:
        eff = max(0.0, min(S_CAP, slope_shrunk * k))

    if eff > 0.001:
        projected = base * sum(math.exp(eff * t)
                               for t in range(1, FORECAST_DAYS + 1))
    else:
        projected = base * FORECAST_DAYS
    need = VISIT_TARGET - visits
    coverage = projected / need if need > 0 else 0.0

    return {
        "cov": coverage,
        "m": m,
        "rms": rms,
        "q": quality,
        "base": base,
        "age": age,
        "se": eff,
        "spike": spike,
    }


def week_drift(games):
    """Platform drift from established (>= 25k visits) games: the ratio of
    their total daily visits in the last 7 days to the first 7 days."""
    first = 0
    last = 0
    for g in games:
        if (g.get("visits") or 0) < ELIGIBLE_MAX:
            continue
        dv = g.get("daily_visits") or []
        if len(dv) < 7:
            continue
        first += sum(dv[:7])
        last += sum(dv[-7:])
    if first <= 0:
        return 1.0
    return last / first


def features(game, a, drift):
    return [
        _clamp(math.log(max(a["cov"], 1e-3)), -3.0, 4.0),
        math.log(a["m"] + 1),
        min(a["rms"], 1.5),
        _clamp(math.log(max(a["q"], 0.02)), -2.0, 2.0),
        _clamp(math.log(max(a["base"], 1.0) / 100.0), -2.0, 4.0),
        math.log(a["age"] + 1),
        drift,
        a["se"],
        1.0 if a["m"] <= 7 else 0.0,
    ]


def breakout_prob(feat):
    z = LOGIT_B + sum(w * (x - mu) / sd
                      for w, x, mu, sd in zip(LOGIT_W, feat, LOGIT_MU, LOGIT_SD))
    return _logistic(z)


def expected_scores(probs, p_dead):
    """Expected nDCG for each list length 0..10.

    T, the number of breakouts, is 0 with probability p_dead; otherwise
    Poisson with mean max(1.5, sum of probs), conditioned on T >= 1 and
    capped at 20.  A pick's expected gain is its probability times its
    rank discount; the denominator depends on T and the list length.
    """
    t_probs = {}
    if p_dead >= 1.0:
        t_probs[0] = 1.0
    else:
        lam = max(0.5, max(1.5, sum(probs)))
        raw = {}
        for t in range(1, 21):
            raw[t] = math.exp(-lam) * lam ** t / math.factorial(t)
        total = sum(raw.values())
        for t, v in raw.items():
            t_probs[t] = (1.0 - p_dead) * v / total
        t_probs[0] = p_dead
    out = []
    n_avail = len(probs)
    for n in range(MAX_PICKS + 1):
        if n == 0:
            out.append(t_probs.get(0, 0.0))
            continue
        gain = sum(probs[i] * DISCOUNT[i] for i in range(min(n, n_avail)))
        total = 0.0
        for t, pt in t_probs.items():
            if t == 0:
                continue
            denom = sum(DISCOUNT[i] for i in range(max(n, min(t, MAX_PICKS))))
            total += pt * gain / denom
        out.append(total)
    return out


def rank(snapshot):
    games = snapshot.get("games") or []
    drift = week_drift(games)
    scored = []
    for g in games:
        visits = g.get("visits")
        if visits is None or visits >= ELIGIBLE_MAX:
            continue
        a = analyze(g)
        if a is None:
            continue
        p = breakout_prob(features(g, a, drift))
        scored.append((p, str(g.get("id")), a))
    # Likeliest first; id breaks ties so the run is byte-deterministic.
    scored.sort(key=lambda r: (-r[0], r[1]))
    probs = [s[0] for s in scored]

    # How much established evidence is there?  Dead weeks show almost
    # none: their strongest established games stay weak.  The inference
    # needs a real established set to mean anything: a tiny snapshot (the
    # brief's 2-game example has no game with 10 observed days) carries
    # no dead-week evidence at all, so p_dead stays 0 there.
    est = [s for s in scored if s[2]["m"] >= 10]
    if len(est) < 5:
        p_dead = 0.0
    else:
        sum_p_est = sum(s[0] for s in est)
        max_p_est = max([s[0] for s in est] + [0.0])
        n_est_hi = sum(1 for s in est if s[0] > 0.25)
        dead_score = (1.5 - sum_p_est) + 3.0 * (0.22 - max_p_est) - 0.8 * n_est_hi
        p_dead = _logistic(1.5 * dead_score)

    scores = expected_scores(probs, p_dead)
    best_n = max(range(MAX_PICKS + 1), key=lambda i: scores[i])
    best_n = min(best_n, len(scored))
    return [s[1] for s in scored[:best_n]]


def find_case():
    """Return (input_path, output_path) for the graded file layout, or
    (None, None) when running locally without /input."""
    try:
        names = sorted(os.listdir("/input"))
    except OSError:
        names = []
    ins = [nm for nm in names if nm.endswith(".in")]
    if ins:
        case_id = ins[0][:-3]
        return os.path.join("/input", ins[0]), os.path.join("/output", case_id + ".out")
    return None, None


def main(argv):
    in_path = None
    out_path = None
    if len(argv) > 1:
        in_path = argv[1]
    if len(argv) > 2:
        out_path = argv[2]
    if in_path is None:
        in_path, out_path = find_case()
    try:
        if in_path is not None:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
        else:
            snapshot = json.load(sys.stdin)
    except Exception:
        snapshot = {"games": []}
    try:
        picks = rank(snapshot)
    except Exception:
        picks = []
    text = json.dumps({"ranked": picks}) + "\n"
    try:
        if out_path is not None:
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(text)
        else:
            sys.stdout.write(text)
    except Exception:
        # Last resort: never crash without an answer if stdout is available.
        try:
            sys.stdout.write(text)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
