#!/usr/bin/env python3
"""Undervisited Radar v2 — rank the next Roblox breakout.

One snapshot in, the games under 25,000 visits most likely to pass
100,000 visits within 30 days out, best first.

Model: a fixed-weight logistic regression over 17 per-game features
(level, trend, spike, fade, favorites, session length, age, size,
week-level slope signals, and need-vs-current-rate ratios). The
weights are frozen constants — nothing is refit at run time.

Three v2 decision rules sit on top of the model:
  (a) session length is winsorized at 25 minutes and favorites share
      at 0.09 before scoring (the breakout rate turns down past both);
  (b) the answer length follows the week kind from the median slope
      (quiet weeks short, viral weeks up to 10);
  (c) a live week with no candidate at p >= 0.20 still answers its
      top 3 instead of answering empty.
A week answers empty only when both week slopes sit below the dead
thresholds (totSlope < 0.008 and medSlope < -0.005).

Pure standard library, deterministic: the same input always produces
the same output bytes. The program never crashes on bad input — a
model failure falls back to a last-3-days ranking, and a fallback
failure answers an empty list.
"""

import json
import math
import os
import sys

ELIGIBLE_MAX_VISITS = 25000
TARGET_VISITS = 100000
BIAS = -5.189636

# Feature means, standard deviations, and weights, in the feature
# order of game_features() below. Fitted once, offline, on the
# practice weeks; frozen for the entry.
MU = [2.046495, 0.009213, 0.007564, 0.008851, 3.493377, 0.719861,
      0.052467, 13.89871, 97.71957, 3.50054, 11.931613, 0.02595,
      0.003201, 13.756129, 0.026276, 2.938094, 2.976519]
SD = [0.671468, 0.042556, 0.038769, 0.078289, 7.586081, 0.207242,
      0.029847, 7.748136, 130.055692, 0.571093, 4.02776, 0.021986,
      0.017773, 7.463884, 0.107659, 0.704383, 0.688051]
W = [0.387191, 0.085428, 0.330289, -0.327202, -1.00305, 0.325737,
     0.403815, 0.290419, -0.126568, 0.277561, -0.407899, -0.023358,
     0.480047, 0.194883, 0.879258, -0.357275, -0.190969]


def _num(value, default=0.0):
    """float() that never raises: a bad value degrades to `default`.

    One malformed record used to abort the whole model ranking — the
    snapshot silently fell back to a crude top-10, or to an empty list
    when the bad record was eligible. A bad value now behaves like a
    zero instead, so the game stays rankable and the other games are
    unaffected.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def least_squares_slope(xs, ys):
    """Slope of y against x; 0.0 with fewer than 2 points or zero x variance."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0
    return num / den


def median(values):
    """Plain median; 0.0 for an empty list."""
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def game_id(game):
    gid = game.get("id")
    return str(gid) if gid is not None else ""


def game_signals(game):
    """Per-game raw signals from one snapshot record."""
    raw_d = game.get("daily_visits")
    if isinstance(raw_d, (list, tuple)):
        d = [_num(v) for v in raw_d]
    else:
        d = []
    n = len(d)
    nz = [i for i, v in enumerate(d) if v > 0]
    nnz = len(nz)
    l3 = sum(d[-3:]) / len(d[-3:]) if n else 0.0
    l7 = sum(d[-7:]) / len(d[-7:]) if n else 0.0

    logd = [math.log(v + 1.0) for v in d]
    slope = least_squares_slope([float(i) for i in nz],
                                [logd[i] for i in nz])

    if n:
        peak = 0
        for i in range(1, n):
            if d[i] > d[peak]:
                peak = i
        peakv = d[peak]
    else:
        peak = 0
        peakv = 0.0

    ex_idx = [i for i in nz if i != peak]
    if len(ex_idx) >= 2:
        slope_ex = least_squares_slope([float(i) for i in ex_idx],
                                       [logd[i] for i in ex_idx])
    else:
        slope_ex = slope

    s7_idx = [i for i in nz if i >= n - 7]
    if len(s7_idx) >= 2:
        slope7 = least_squares_slope([float(i) for i in s7_idx],
                                     [logd[i] for i in s7_idx])
    else:
        slope7 = slope

    pre = [d[i] for i in range(peak) if d[i] > 0]
    pre_med = median(pre) if pre else 0.0
    spike_size = peakv / max(1.0, pre_med) if pre_med > 0 else 0.0
    if n and peak < n - 1:
        fade = (sum(d[peak + 1:]) / len(d[peak + 1:])) / max(1.0, float(peakv))
    else:
        fade = 1.0

    visits = _num(game.get("visits"))
    fav_raw = _num(game.get("favorites")) / max(1.0, visits)
    shrink = max(0.0, (nnz - 1) / (nnz + 3)) ** 2
    sess = min(_num(game.get("avg_session_min")), 25.0)
    fav = min(fav_raw, 0.09)

    return {
        "slope": slope,
        "slope_ex": slope_ex,
        "slope7": slope7,
        "spike_size": spike_size,
        "fade": fade,
        "fav": fav,
        "sess": sess,
        "age": _num(game.get("days_since_release")),
        "log_vis": math.log10(visits + 1.0),
        "nnz": nnz,
        "l3": l3,
        "l7": l7,
        "shrink": shrink,
        "need": TARGET_VISITS - visits,
        "log_l3": math.log10(l3 + 1.0),
    }


def week_signals(games, sigs, eligible_idx):
    """Week-level signals computed over the whole snapshot."""
    ndays = 0
    for game in games:
        d = game.get("daily_visits") or []
        if len(d) > ndays:
            ndays = len(d)
    totals = [0.0] * ndays
    for game in games:
        for i, v in enumerate(game.get("daily_visits") or []):
            totals[i] += _num(v)
    if ndays >= 2:
        tot_slope = least_squares_slope(
            [float(i) for i in range(ndays)],
            [math.log(t + 1.0) for t in totals])
    else:
        tot_slope = 0.0
    med_slope = median([sigs[i]["slope"] for i in eligible_idx])
    n_sust = 0
    for i in eligible_idx:
        s = sigs[i]
        if s["slope"] > 0.10 and s["fade"] > 0.7 and s["spike_size"] < 3:
            n_sust += 1
    return tot_slope, med_slope, float(n_sust)


def breakout_prob(sig, tot_slope, med_slope, n_sust):
    """Fixed-weight logistic regression; z clamped to [-30, 30]."""
    slope_s = sig["slope"] * sig["shrink"]
    slope_ex_s = sig["slope_ex"] * sig["shrink"]
    slope7_s = sig["slope7"] * sig["shrink"]
    x = [
        sig["log_l3"],
        slope_s,
        slope_ex_s,
        slope7_s,
        sig["spike_size"],
        sig["fade"],
        sig["fav"],
        sig["sess"],
        sig["age"],
        sig["log_vis"],
        float(sig["nnz"]),
        tot_slope,
        med_slope,
        n_sust,
        slope_s * sig["log_l3"],
        math.log10(max(1.0, sig["need"]) / max(1.0, sig["l3"])),
        math.log10(max(1.0, sig["need"]) / max(1.0, sig["l7"])),
    ]
    z = BIAS
    for wi, xi, mui, sdi in zip(W, x, MU, SD):
        z += wi * (xi - mui) / sdi
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_games(data):
    """The model ranking; raises only on malformed input."""
    games = data.get("games") or []
    eligible_idx = [i for i, g in enumerate(games)
                    if _num(g.get("visits")) < ELIGIBLE_MAX_VISITS]
    if not eligible_idx:
        return []
    sigs = [game_signals(g) for g in games]
    tot_slope, med_slope, n_sust = week_signals(games, sigs, eligible_idx)
    if tot_slope < 0.008 and med_slope < -0.005:
        return []
    scored = []
    for i in eligible_idx:
        p = breakout_prob(sigs[i], tot_slope, med_slope, n_sust)
        scored.append((game_id(games[i]), p))
    scored.sort(key=lambda t: (-t[1], t[0]))
    n20 = sum(1 for _, p in scored if p >= 0.20)
    if n20 == 0:
        k = min(3, len(scored))
    elif med_slope < -0.002:
        k = min(n20, 2)
    elif med_slope > 0.02:
        k = min(10, len(scored))
    else:
        k = min(n20, 10)
    return [gid for gid, _ in scored[:k]]


def fallback_rank(data):
    """Last-3-days ranking, used only when the model itself errors."""
    games = data.get("games") or []
    eligible = [g for g in games
                if _num(g.get("visits")) < ELIGIBLE_MAX_VISITS]

    def l3_of(game):
        raw_d = game.get("daily_visits")
        d = raw_d if isinstance(raw_d, (list, tuple)) else []
        if not d:
            return 0.0
        return sum(_num(v) for v in d[-3:]) / len(d[-3:])

    eligible.sort(key=lambda g: (-l3_of(g), game_id(g)))
    return [game_id(g) for g in eligible[:10]]


def solve(data):
    try:
        return rank_games(data)
    except Exception:
        try:
            return fallback_rank(data)
        except Exception:
            return []


def emit_empty():
    """Last-resort answer; never crashes, never prints a traceback."""
    text = '{"ranked": []}\n'
    if len(sys.argv) > 2:
        try:
            with open(sys.argv[2], "w", encoding="utf-8") as fh:
                fh.write(text)
            return
        except OSError:
            pass
    sys.stdout.write(text)


def run():
    if len(sys.argv) > 1:
        with open(sys.argv[1], "r", encoding="utf-8") as fh:
            data = json.load(fh)
        text = json.dumps({"ranked": solve(data)}) + "\n"
        if len(sys.argv) > 2:
            with open(sys.argv[2], "w", encoding="utf-8") as fh:
                fh.write(text)
        else:
            sys.stdout.write(text)
        return
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if names:
        case_id = names[0][:-3]
        with open(os.path.join(in_dir, names[0]), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, case_id + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": solve(data)}) + "\n")
        return
    raw = sys.stdin.read()
    data = json.loads(raw) if raw.strip() else {"games": []}
    sys.stdout.write(json.dumps({"ranked": solve(data)}) + "\n")


def main():
    try:
        run()
    except Exception:
        emit_empty()


if __name__ == "__main__":
    main()
