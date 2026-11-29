#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (stdlib only).

Pipeline: log-values -> floor/inactive mask (Otsu on log values, guarded)
-> despike (isolated glitches) -> rules A/B (active count/span)
-> binned-median changepoint scan (step / rise / spike models, SSE in
log space) -> rule C (short elevated tail) -> shape classification
-> onset refined to reading level, reported as midpoint of the raw
adjacent readings bracketing the first changed reading.
"""
import json, math, os, sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def otsu_floor(y):
    """Return set of indices judged low-floor (inactive) readings."""
    n = len(y)
    if n < 8:
        return set()
    s = sorted(y)
    # Otsu split on sorted log values
    tot = sum(s)
    best, bi = -1.0, -1
    left_n, left_s = 0, 0.0
    for i in range(n - 1):
        left_n += 1
        left_s += s[i]
        rn = n - left_n
        if left_n < 3 or rn < 3:
            continue
        lm = left_s / left_n
        rm = (tot - left_s) / rn
        between = left_n * rn * (lm - rm) ** 2
        if between > best:
            best, bi = between, i
    if bi < 0:
        return set()
    low = s[:bi + 1]
    high = s[bi + 1:]
    lmed, hmed = median(low), median(high)
    # tight low cluster? use IQR so a few transition readings do not
    # veto an otherwise tight floor cluster.
    q1 = low[len(low) // 4]
    q3 = low[(3 * len(low)) // 4]
    spread = q3 - q1
    gap = hmed - lmed
    # floor: clearly separated, tight, and tiny in absolute terms
    # (inactive floor lives near zero). The ratio-only alternative
    # was removed: on an accelerating rise the early baseline sits
    # >20x below the late values and would be eaten as "floor".
    if gap < 1.1 or spread > 0.9:
        return set()
    if math.exp(lmed) > 0.15:
        return set()
    thr = 0.5 * (low[-1] + high[0])
    return {i for i, v in enumerate(y) if v <= thr}


def despike(t, y):
    """Mark isolated glitches: deviate strongly from local median."""
    n = len(y)
    if n < 5:
        return set()
    diffs = [abs(y[i + 1] - y[i]) for i in range(n - 1)]
    sig = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.0
    lim = max(0.9, 6.0 * sig)
    bad = set()
    for i in range(n):
        nb = [y[j] for j in range(max(0, i - 3), min(n, i + 4)) if j != i]
        if abs(y[i] - median(nb)) > lim:
            bad.add(i)
    # A glitch must be isolated: keep flagged runs of at most 2
    # consecutive readings (a longer run is a level shift, whose
    # first readings also deviate from the local median).
    cand = set()
    i = 0
    bl = sorted(bad)
    while i < len(bl):
        j = i
        while j + 1 < len(bl) and bl[j + 1] == bl[j] + 1:
            j += 1
        if j - i + 1 <= 2:
            cand.update(bl[i:j + 1])
        i = j + 1
    # Persistence test: a glitch is followed by a return to the
    # baseline, while a genuine departure stays elevated. A flagged
    # reading whose following readings stay far from the preceding
    # baseline is the start of a departure, not a glitch.
    out = set()
    for i in cand:
        before = [y[j] for j in range(max(0, i - 3), i)]
        after = [y[j] for j in range(i + 1, min(n, i + 4))]
        if not after:
            out.add(i)
            continue
        if not before:
            if abs(y[i] - median(after)) > lim:
                out.add(i)
            continue
        if abs(median(after) - median(before)) < 0.35:
            out.add(i)
    return out


def bin_series(t, y, span):
    """Time-binned medians: bin width targets ~50 bins, min 3 days."""
    w = max(3.0, span / 50.0)
    bins = {}
    for ti, yi in zip(t, y):
        k = int((ti - t[0]) // w)
        bins.setdefault(k, []).append((ti, yi))
    bt, bv, bw = [], [], []
    bstart = []
    for k in sorted(bins):
        pts = bins[k]
        bt.append(median([p[0] for p in pts]))
        bv.append(median([p[1] for p in pts]))
        bw.append(len(pts))
        bstart.append(min(p[0] for p in pts))
    return bt, bv, bw, bstart


def sse_stats(v):
    n = len(v)
    s = sum(v)
    ss = sum(x * x for x in v)
    return n, s, ss


def seg_sse(n, s, ss):
    if n == 0:
        return 0.0
    return max(0.0, ss - s * s / n)


def lin_sse(x, v):
    n = len(v)
    if n < 3:
        return seg_sse(*sse_stats(v)), 0.0
    sx = sum(x)
    sy = sum(v)
    sxx = sum(a * a for a in x)
    sxy = sum(a * b for a, b in zip(x, v))
    den = n * sxx - sx * sx
    if den <= 0:
        return seg_sse(*sse_stats(v)), 0.0
    b = (n * sxy - sx * sy) / den
    a = (sy - b * sx) / n
    ss = sum((vi - a - b * xi) ** 2 for xi, vi in zip(x, v))
    return max(0.0, ss), b


def lin_fit_se(x, v):
    """Linear fit returning (intercept, slope, slope standard error)."""
    n = len(v)
    if n < 3:
        return 0.0, 0.0, 1e9
    sx = sum(x)
    sy = sum(v)
    sxx = sum(a * a for a in x)
    sxy = sum(a * b for a, b in zip(x, v))
    den = n * sxx - sx * sx
    if den <= 0:
        return sy / n, 0.0, 1e9
    b = (n * sxy - sx * sy) / den
    a = (sy - b * sx) / n
    ss = sum((vi - a - b * xi) ** 2 for xi, vi in zip(x, v))
    s2 = ss / max(1, n - 2)
    se = math.sqrt(s2 * n / den) if den > 0 else 1e9
    return a, b, se


def quad_fit_sse(xs, ys):
    """SSE of a least-squares quadratic fit; falls back to linear."""
    n = len(ys)
    if n < 4:
        return seg_sse(*sse_stats(ys))
    m = sum(xs) / n
    sc = max(1.0, (max(xs) - min(xs)) / 2.0)
    u = [(x - m) / sc for x in xs]
    S = [0.0] * 5
    T = [0.0] * 3
    for ui, vi in zip(u, ys):
        p = 1.0
        for k in range(5):
            S[k] += p
            p *= ui
        p = 1.0
        for k in range(3):
            T[k] += p * vi
            p *= ui
    A = [[S[0], S[1], S[2], T[0]],
         [S[1], S[2], S[3], T[1]],
         [S[2], S[3], S[4], T[2]]]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            return seg_sse(*sse_stats(ys))
        A[col], A[piv] = A[piv], A[col]
        for r in range(col + 1, 3):
            f = A[r][col] / A[col][col]
            for c in range(col, 4):
                A[r][c] -= f * A[col][c]
    c = [0.0] * 3
    for r in (2, 1, 0):
        c[r] = (A[r][3] - sum(A[r][k] * c[k] for k in range(r + 1, 3))) / A[r][r]
    ss = 0.0
    for ui, vi in zip(u, ys):
        ss += (vi - (c[0] + c[1] * ui + c[2] * ui * ui)) ** 2
    return max(0.0, ss)


def pinned_quad_tau(ct, cy, pre_med, t_cross):
    """Onset of a rise by broken-line search on the readings: for
    each candidate breakpoint tau, readings before tau sit at
    pre_med and readings after tau follow a quadratic pinned to
    pre_med at tau. The pin is what identifies tau: a late tau must
    explain the early post readings as flat, which costs SSE. The
    fitted initial slope is forced non-negative, so the fit cannot
    first fall and only later rise (which would let an early tau
    emulate a later onset). Search is restricted to a window around
    the first crossing so it stays fast even for very long series.
    Returns the average of the best breakpoint and the centre of
    the near-optimal plateau (tau is weakly identified when the
    rise starts slowly)."""
    lo = t_cross - 20.0
    hi = t_cross + 2.0
    cands = sorted({t for t in ct if lo <= t <= hi})
    if len(cands) < 3:
        return None
    win_lo = max(ct[0], t_cross - 25.0)
    win_hi = min(ct[-1], t_cross + 30.0)
    pre_all = [(t, v) for t, v in zip(ct, cy) if win_lo <= t < hi]
    post_all = [(t, v) for t, v in zip(ct, cy) if lo <= t <= win_hi]
    best = None
    results = []
    for tau in cands:
        pre = [v for t, v in pre_all if t < tau]
        post = [(t, v) for t, v in post_all if t >= tau]
        if len(pre) < 10 or len(post) < 10:
            continue
        sse = sum((v - pre_med) ** 2 for v in pre)
        # pinned quadratic: y - pre = b*u + c*u^2, u = t - tau
        S11 = S12 = S22 = T1 = T2 = 0.0
        for t, v in post:
            u = t - tau
            d = v - pre_med
            S11 += u * u
            S12 += u ** 3
            S22 += u ** 4
            T1 += u * d
            T2 += u * u * d
        det = S11 * S22 - S12 * S12
        if abs(det) < 1e-12:
            b = T1 / S11 if S11 > 0 else 0.0
            sse += sum((v - pre_med - b * (t - tau)) ** 2
                       for t, v in post)
        else:
            b = (T1 * S22 - T2 * S12) / det
            c = (S11 * T2 - S12 * T1) / det
            if b < 0:
                b = 0.0
                c = max(0.0, T2 / S22) if S22 > 0 else 0.0
            sse += sum((v - pre_med - b * (t - tau)
                        - c * (t - tau) ** 2) ** 2 for t, v in post)
        results.append((sse, tau))
        if best is None or sse < best[0]:
            best = (sse, tau)
    if not results:
        return None
    thr = best[0] * 1.03 + 0.005
    near = sorted(tau for sse, tau in results if sse <= thr)
    return 0.5 * (best[1] + near[len(near) // 2])


def rescue_rise(bt, bv, ct, cy):
    """Fallback for accelerating rises, whose SSE is dominated by the
    tail so the single-changepoint scan puts the break far too late.
    Grid-search a pinned quadratic broken line over the binned
    medians; accept only a large gain with reading-level confirmation.
    Returns (tau, pre_med) or None."""
    m = len(bt)
    if m < 8:
        return None
    tot = seg_sse(m, sum(bv), sum(v * v for v in bv))
    best = None
    for k in range(3, m - 3):
        pre = bv[:k]
        post = bv[k:]
        pre_med = median(pre)
        sse = sum((v - pre_med) ** 2 for v in pre)
        sse += quad_fit_sse(bt[k:], post)
        gain = tot - sse
        if best is None or gain > best[0]:
            best = (gain, bt[k], pre_med)
    if best is None:
        return None
    gain, tau, pre_med = best
    if gain < max(0.6 * tot, 0.35):
        return None
    # the fitted rise must be material, not a wobble on a flat series
    late = [v for t, v in zip(bt, bv) if t >= tau + (bt[-1] - tau) * 0.6]
    if not late or median(late) - pre_med < 0.5:
        return None
    n_pre = sum(1 for x in ct if x < tau)
    n_post = sum(1 for x in ct if x >= tau)
    if n_pre < 6 or n_post < 7:
        return None
    if tau - ct[0] < 10.0 or ct[-1] - tau < 14.0:
        return None
    return tau, pre_med


def restart_suspect(ts, floor, t_on):
    """True if a bump starts within 5 days after a long inactive
    stretch (floor readings spanning >= 7d) or a sampling gap >= 7d:
    that is a restart transient, not a spike."""
    ends = []
    idxs = sorted(floor)
    if idxs:
        start = prev = idxs[0]
        for j in idxs[1:]:
            if j == prev + 1:
                prev = j
            else:
                if ts[prev] - ts[start] >= 7.0:
                    ends.append(ts[prev])
                start = prev = j
        if ts[prev] - ts[start] >= 7.0:
            ends.append(ts[prev])
    for i in range(len(ts) - 1):
        if ts[i + 1] - ts[i] >= 7.0 and ts[i] < t_on:
            ends.append(ts[i])
    return any(0.0 <= t_on - e < 5.0 for e in ends)


def spike_scan(bt, bv, ct, cy):
    """Two-changepoint bump scan on binned medians. Returns
    (gain, k, m, pre_med, bump_med, post_med) or None."""
    m = len(bt)
    if m < 7:
        return None
    pre_s = [0.0] * (m + 1)
    pre_q = [0.0] * (m + 1)
    for i, v in enumerate(bv):
        pre_s[i + 1] = pre_s[i] + v
        pre_q[i + 1] = pre_q[i] + v * v
    tot = seg_sse(m, pre_s[m], pre_q[m])
    best = None
    for k in range(2, m - 4):
        for mm in range(k + 1, m - 2):
            n0, n1, n2 = k, mm - k, m - mm
            if n0 < 2 or n1 < 1 or n2 < 3:
                continue
            sse = (seg_sse(n0, pre_s[k], pre_q[k])
                   + seg_sse(n1, pre_s[mm] - pre_s[k], pre_q[mm] - pre_q[k])
                   + seg_sse(n2, pre_s[m] - pre_s[mm], pre_q[m] - pre_q[mm]))
            gain = tot - sse
            if best is None or gain > best[0]:
                pre_med = pre_s[k] / n0
                bump_med = (pre_s[mm] - pre_s[k]) / n1
                post_med = (pre_s[m] - pre_s[mm]) / n2
                best = (gain, k, mm, pre_med, bump_med, post_med)
    return (best, tot) if best else None


def scan(bt, bv):
    """Best changepoint (bin index) under step / rise models.

    Step is preferred unless the rise fit is clearly better: a step
    seen through sparse bins can look like a gradual rise, while a
    true rise is fitted far better by a line than by one jump.
    Returns (best_step, best_rise, tot) where each best is
    (gain, k, shift, slope)."""
    m = len(bt)
    if m < 6:
        return None
    pre_n = [0] * (m + 1)
    pre_s = [0.0] * (m + 1)
    pre_q = [0.0] * (m + 1)
    for i, v in enumerate(bv):
        pre_n[i + 1] = pre_n[i] + 1
        pre_s[i + 1] = pre_s[i] + v
        pre_q[i + 1] = pre_q[i] + v * v
    tot = seg_sse(m, pre_s[m], pre_q[m])
    best_step = None
    best_rise = None
    for k in range(3, m - 2):
        n0, s0, q0 = pre_n[k], pre_s[k], pre_q[k]
        n1 = m - k
        s1 = pre_s[m] - s0
        q1 = pre_q[m] - q0
        if n0 < 3 or n1 < 3:
            continue
        step_sse = seg_sse(n0, s0, q0) + seg_sse(n1, s1, q1)
        gain_step = tot - step_sse
        rise_sse, slope = lin_sse(bt[k:], bv[k:])
        rise_sse += seg_sse(n0, s0, q0)
        gain_rise = tot - rise_sse
        shift = s1 / n1 - s0 / n0
        if best_step is None or gain_step > best_step[0]:
            best_step = (gain_step, k, shift, 0.0)
        if best_rise is None or gain_rise > best_rise[0]:
            best_rise = (gain_rise, k, shift, slope)
    return best_step, best_rise, tot


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    y = [math.log(max(v, 1e-12)) for v in vs]
    floor = otsu_floor(y)
    act_t = [ts[i] for i in range(n) if i not in floor]
    act_y = [y[i] for i in range(n) if i not in floor]
    # Rule A / B use active readings; glitches count, floor does not.
    na = len(act_t)
    if na < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None
    gl = despike(act_t, act_y)
    ct = [act_t[i] for i in range(na) if i not in gl]
    cy = [act_y[i] for i in range(na) if i not in gl]
    if len(ct) < 15:
        return "insufficient_data", None
    span = ct[-1] - ct[0]
    bt, bv, bw, bstart = bin_series(ct, cy, span)
    res = scan(bt, bv)
    # noise scale from reading-level successive diffs (trend-free at
    # this scale); bin diffs would inflate it on rising series.
    rdiffs = [abs(cy[i + 1] - cy[i]) for i in range(len(cy) - 1)]
    sig = 1.4826 * median(rdiffs) / math.sqrt(2.0) if rdiffs else 0.1
    sig = max(sig, 0.02)
    change = None
    if res is not None:
        best_step, best_rise, tot = res
        # rise wins only if clearly better than the best step
        if best_rise[0] > best_step[0] * 1.15 + 0.05:
            gain, k, shift, slope = best_rise
            kind = "rise"
        else:
            gain, k, shift, slope = best_step
            kind = "step"
        pre = bv[:k]
        post = bv[k:]
        pre_med = median(pre)
        post_med = median(post)
        post_first = median(post[:max(1, len(post) // 3)])
        post_last = median(post[-max(1, len(post) // 3):])
        pf, pl = post_first, post_last
        post_span = bt[-1] - bt[k]
        # late-post slope: fit only the last two thirds of the post
        # segment, so a step's finite ramp does not read as a rise.
        late0 = k + len(post) // 3
        _, late_slope = lin_sse(bt[late0:], bv[late0:])
        late_span = bt[-1] - bt[late0] if late0 < len(bt) else 0.0
        # full-post slope with standard error: a rise must be a
        # significant sustained slope, not cycle aliasing in the bins.
        _, post_slope, post_se = lin_fit_se(bt[k:], bv[k:])
        n_post_bins = len(post)
        # reading-level confirmation counts around bin k; use the bin's
        # first reading as the cut so a transition bin is not counted
        # as wholly post-change (its median time is biased late).
        tcut = bstart[k]
        n_pre_r = sum(1 for x in ct if x < tcut)
        n_post_r = sum(1 for x in ct if x >= tcut)
        post_r_span = (ct[-1] - tcut) if n_post_r else 0.0
        pre_r_span = (tcut - ct[0]) if n_pre_r else 0.0
        confirmed = (n_pre_r >= 6 and pre_r_span >= 10.0 and
                     n_post_r >= 7 and post_r_span >= 14.0)
        # gain threshold: SSE drop must be a large share of the total
        # variance, with an absolute floor so near-flat series (tiny
        # tot) never qualify on a relative gain alone.
        sig_gain = gain > max(0.30 * tot, 0.08)
        level = abs(post_med - pre_med)
        rise_sig = (kind == "rise" and post_slope * post_span > 0.25
                    and pl - pre_med > 0.2 and post_slope > 2.5 * post_se)
        if confirmed and sig_gain and (level > 0.13 or rise_sig):
            change = (k, kind, pre_med, post_med, post_first, post_last,
                      slope, tcut, late_slope, late_span,
                      post_slope, post_se, post_span)
    # Spike is checked with its own two-changepoint scan: a bump that
    # recovers cannot be found reliably from a single changepoint,
    # because the single-change fit averages the bump with the
    # recovery and washes the level shift out.
    sp = spike_scan(bt, bv, ct, cy)
    if sp is not None:
        (sgain, sk, sm, spre, sbump, spost), stot = sp
        t_on = bstart[sk]
        t_rec = bstart[sm]
        n_pre_r = sum(1 for x in ct if x < t_on)
        n_post_r = sum(1 for x in ct if x >= t_on)
        n_rec_r = sum(1 for x in ct if x >= t_rec)
        rec_span = (ct[-1] - t_rec) if n_rec_r else 0.0
        pre_span = (t_on - ct[0]) if n_pre_r else 0.0
        post_span = (ct[-1] - t_on) if n_post_r else 0.0
        n_elev = sum(1 for i in range(len(ct))
                     if ct[i] >= t_on and cy[i] - spre > 0.25)
        speak = max(bv[sk:sm]) if sm > sk else sbump
        transient = (restart_suspect(ts, floor, t_on)
                     and (t_rec - t_on) < 14.0)
        # a genuine spike holds its elevation; a heavy-tail noise
        # jump decays within a few readings, so its second half sits
        # far below its first half.
        bump_rs = [(ct[i], cy[i]) for i in range(len(ct))
                   if t_on <= ct[i] < t_rec and cy[i] - spre > 0.25]
        decaying = False
        if len(bump_rs) >= 6:
            mid = 0.5 * (bump_rs[0][0] + bump_rs[-1][0])
            fh = median([v for t, v in bump_rs if t <= mid])
            sh = median([v for t, v in bump_rs if t > mid])
            decaying = fh - sh > 0.45
        if (sgain > max(0.30 * stot, 0.08)
                and sbump - spre > max(0.4, 4.0 * sig) and n_elev >= 8
                and not transient and not decaying
                and abs(spost - spre) < 0.45
                and abs(spost - spre) < 0.6 * max(speak - spre, 0.05)
                and n_pre_r >= 6 and pre_span >= 10.0
                and n_post_r >= 7 and post_span >= 14.0
                and n_rec_r >= 7 and rec_span >= 5.0):
            onset = refine_onset(ts, vs, act_t, act_y, gl, spre, sbump,
                                 t_on, sig, "spike_recovery",
                                 sbump - spre)
            return "spike_recovery", onset
    if change is not None:
        (k, kind, pre_med, post_med, pf, pl, slope, tcut,
         late_slope, late_span, post_slope, post_se, post_span) = change
        peak = max(bv[k:])
        # spike: elevation must be supported by several readings, so a
        # short correlated-noise excursion cannot pass as a spike.
        n_elev = sum(1 for i in range(len(ct))
                     if ct[i] >= tcut and cy[i] - pre_med > 0.25)
        recovered = (abs(pl - pre_med) < 0.45
                     and abs(pl - pre_med) < 0.6 * max(peak - pre_med, 0.05))
        elevated = pf - pre_med > 0.25
        if (elevated and recovered and peak - pre_med > 0.3
                and n_elev >= 5):
            label = "spike_recovery"
            level = peak
        elif (post_slope > 0 and post_slope * post_span > 0.25
              and post_slope > 2.5 * post_se and pl - pf > 0.15
              and pl - pre_med > 0.3
              and post_slope * post_span > 0.4 * abs(post_med - pre_med)):
            label = "sustained_rise"
            level = post_med
        elif post_med - pre_med > 0.13:
            label = "step_stable"
            level = post_med
        else:
            label = "no_change"
            level = post_med
        if label == "no_change":
            # fall through to the rescue and rule C checks below
            pass
        elif label == "sustained_rise":
            # onset by pinned broken-line search on the readings
            idx = first_crossing(act_t, act_y, gl,
                                 pre_med + min(max(0.12, 2.5 * sig), 0.25),
                                 tcut)
            t_cross = act_t[idx] if idx is not None else tcut
            tau = pinned_quad_tau(ct, cy, pre_med, t_cross)
            if tau is not None:
                return label, float(min(max(tau, ct[0]), ct[-1]))
        if label != "no_change":
            onset = refine_onset(ts, vs, act_t, act_y, gl, pre_med, level,
                                 tcut, sig, label, post_med - pre_med)
            return label, onset
    # Rescue: an accelerating rise the single-changepoint scan missed.
    rr = rescue_rise(bt, bv, ct, cy)
    if rr is not None:
        tau, pre_med = rr
        sig_r = sig
        idx = first_crossing(act_t, act_y, gl,
                             pre_med + min(max(0.12, 2.5 * sig_r), 0.25),
                             tau)
        t_cross = act_t[idx] if idx is not None else tau
        tau2 = pinned_quad_tau(ct, cy, pre_med, t_cross)
        return "sustained_rise", float(min(max(
            tau2 if tau2 is not None else tau, ct[0]), ct[-1]))
    # No confirmed change: rule C (short elevated tail at the very end)
    c = rule_c(act_t, act_y, gl)
    if c:
        return "insufficient_data", None
    return "no_change", None


def rule_c(act_t, act_y, gl):
    """True if a clear upward departure exists only in a 2-5 reading
    tail and last_active - midpoint(last pre-departure, first tail) < 7d."""
    na = len(act_t)
    clean = [i for i in range(na) if i not in gl]
    if len(clean) < 15:
        return False
    # baseline: median of the last up-to-20 clean readings before tail
    # scan tail lengths 2..5 from the end
    for L in range(2, 6):
        tail = clean[-L:]
        pre = clean[:-L]
        if len(pre) < 10:
            continue
        # baseline: a high quantile of the recent pre-tail readings,
        # so a recurring upper operating level is not mistaken for a
        # departure from the baseline.
        recent = sorted(act_y[i] for i in pre[-20:])
        base = recent[(3 * len(recent)) // 4]
        # tail must be clearly elevated: every tail reading above base
        # by a margin a noisy baseline cannot reach by chance
        if not all(act_y[i] - base > 0.4 for i in tail):
            continue
        # and the readings just before the tail must NOT be elevated
        # (departure only at the very end)
        if any(act_y[i] - base > 0.4 for i in pre[-3:]):
            continue
        mid = 0.5 * (act_t[pre[-1]] + act_t[tail[0]])
        if act_t[-1] - mid < 7.0:
            return True
    return False


def first_crossing(act_t, act_y, gl, target, tcut):
    """Index of the first active reading clearly above `target` near
    the cut, sustained by the next clean readings."""
    for i in range(len(act_t)):
        if i in gl:
            continue
        if act_t[i] >= tcut - 30.0 and act_y[i] > target:
            nxt = [j for j in range(i + 1, len(act_t))
                   if j not in gl][:2]
            if len(nxt) >= 1 and all(act_y[j] > target for j in nxt):
                return i
            if not nxt:
                return i
    return None


def refine_onset(ts, vs, act_t, act_y, gl, pre_med, level, tcut, sig,
                 label, shift):
    """First active reading clearly departing from baseline near the
    cut, sustained by the next clean readings. The departure
    threshold is half the level shift, so correlated-noise excursions
    below the shift cannot trigger early. Onset is the midpoint of
    the raw adjacent readings bracketing the first changed reading."""
    if label == "step_stable" or label == "spike_recovery":
        target = pre_med + min(max(0.5 * shift, 2.5 * sig), 0.7 * shift)
    else:
        target = pre_med + min(max(0.12, 2.5 * sig), 0.25)
    idx = first_crossing(act_t, act_y, gl, target, tcut)
    if idx is None:
        idx = min(range(len(act_t)), key=lambda i: abs(act_t[i] - tcut))
    raw_i = raw_index(ts, act_t, idx)
    if raw_i is None or raw_i == 0:
        return float(act_t[idx])
    return float(0.5 * (ts[raw_i - 1] + ts[raw_i]))


def raw_index(ts, act_t, idx):
    """Raw position of the idx-th active reading."""
    ai = 0
    for r in range(len(ts)):
        if ai < len(act_t) and abs(ts[r] - act_t[ai]) < 1e-9:
            if ai == idx:
                return r
            ai += 1
    return None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.loads(f.read())
            ts = [float(x) for x in data["timestamps"]]
            vs = [float(x) for x in data["values"]]
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
