"""Numba kernels for the STJ pulse processing.
:

* Trigger filter: we use the unnormalised trapezoid from ``fastTrap``,
      F[i] = sum(x[i+L+G : i+2L+G]) - sum(x[i : i+L])
  with threshold = k * RMS(F). 
  
  This is based on Connor's BeEST fast trap data he shared on slack.

* Energy: this is a pole-zero-corrected trapezoid. 

For speed, the first RMS pass is done inside the trigger-filter loop. The results are identical
to the original, slower version.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

INT16_MAX = 32767
INT16_MIN = -32768


@njit(cache=True, nogil=True)
def trigger_filter(x, L, G):
    n = x.shape[0] - 2 * L - G
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    out = np.empty(n, dtype=np.int64)
    acc = 0
    for k in range(L + G, 2 * L + G):
        acc += x[k]
    for k in range(L):
        acc -= x[k]
    out[0] = acc
    for i in range(n - 1):
        acc += x[2 * L + G + i] - x[L + G + i] - x[L + i] + x[i]
        out[i + 1] = acc
    return out


@njit(cache=True, nogil=True)
def iterative_rms(f, iterations):
    cutoff2 = np.inf
    rms = 0.0
    for _ in range(max(iterations, 1)):
        tot = 0.0
        cnt = 0
        for v in f:
            v2 = float(v) * float(v)
            if v2 < cutoff2:
                tot += v2
                cnt += 1
        rms = math.sqrt(tot / cnt) if cnt > 0 else 0.0
        cutoff2 = (2.0 * rms) ** 2
    return rms


@njit(cache=True, nogil=True)
def trigger_filter_rms(x, L, G, iterations):
    """Returns (trigger_filter(x, L, G), iterative_rms of it), with identical results to calling the two.

    The first RMS iteration has no cut, so we sum its squares in the filter loop itself and save a pass."""
    n = x.shape[0] - 2 * L - G
    if n <= 0:
        return np.zeros(0, dtype=np.int64), 0.0
    out = np.empty(n, dtype=np.int64)
    acc = 0
    for k in range(L + G, 2 * L + G):
        acc += x[k]
    for k in range(L):
        acc -= x[k]
    out[0] = acc
    tot = float(acc) * float(acc)
    for i in range(n - 1):
        acc += x[2 * L + G + i] - x[L + G + i] - x[L + i] + x[i]
        out[i + 1] = acc
        tot += float(acc) * float(acc)
    rms = math.sqrt(tot / n)
    cutoff2 = (2.0 * rms) ** 2
    for _ in range(max(iterations, 1) - 1):
        tot = 0.0
        cnt = 0
        for v in out:
            v2 = float(v) * float(v)
            if v2 < cutoff2:
                tot += v2
                cnt += 1
        rms = math.sqrt(tot / cnt) if cnt > 0 else 0.0
        cutoff2 = (2.0 * rms) ** 2
    return out, rms


@njit(cache=True, nogil=True)
def pz_trap_height(x, p, pre, post, L, G, search, tau, s=None, c=None):
    """Returns the pulse height (in ADC counts) of the pulse whose onset is near ``p`` in ``x``."""
    w0 = p - pre
    m = pre + post
    a = math.exp(-1.0 / tau) if tau > 0 else 0.0
    if s is None or s.shape[0] < m:
        s = np.empty(m, dtype=np.float64)
    if c is None or c.shape[0] < m + 1:
        c = np.empty(m + 1, dtype=np.float64)
    prev = float(x[w0])
    s[0] = 0.0
    for k in range(1, m):
        cur = float(x[w0 + k])
        s[k] = s[k - 1] + cur - a * prev
        prev = cur
    # The trapezoid T[k] = mean(s[k-L+1..k]) - mean(s[k-2L-G+1..k-L-G]), done with a running sum
    c[0] = 0.0
    for k in range(m):
        c[k + 1] = c[k] + s[k]
    base = 0.0
    nb = 0
    for k in range(pre - 40, pre - 20):
        base += ((c[k + 1] - c[k + 1 - L]) - (c[k + 1 - L - G] - c[k + 1 - 2 * L - G])) / L
        nb += 1
    base /= nb
    best = -1e300
    for k in range(pre, min(pre + search, m)):
        t = ((c[k + 1] - c[k + 1 - L]) - (c[k + 1 - L - G] - c[k + 1 - 2 * L - G])) / L
        if t > best:
            best = t
    return best - base


@njit(cache=True, nogil=True)
def process_channel(x, accept_lo, accept_hi, new_start, last_onset, trig_L, trig_G, sigma_mult,
                    noise_iters, dead, en_L, en_G, pre, post, tau, max_trig,
                    onsets, heights, saturated, all_onsets, sat_lo=INT16_MIN, sat_hi=INT16_MAX):
    """Processes one channel's buffer and writes the results into onsets/heights/saturated.

    """
    n = x.shape[0]
    f, rms = trigger_filter_rms(x, trig_L, trig_G, noise_iters)
    thr = sigma_mult * rms
    off = trig_L + trig_G  # onset = filter index + off
    last_i = last_onset - off
    n_acc = 0
    n_all = 0
    search = trig_L + en_L + en_G + 5
    s_buf = np.empty(pre + post, dtype=np.float64)       # scratch for pz_trap_height
    c_buf = np.empty(pre + post + 1, dtype=np.float64)
    for i in range(f.shape[0]):
        if f[i] > thr and i - last_i >= dead and thr > 0:
            last_i = i
            p = i + off
            if n_all < all_onsets.shape[0]:
                all_onsets[n_all] = p
                n_all += 1
            if accept_lo <= p < accept_hi and n_acc < max_trig:
                sat = False
                for k in range(max(p - 5, 0), min(p + post, n)):
                    if x[k] >= sat_hi or x[k] <= sat_lo:
                        sat = True
                        break
                onsets[n_acc] = p
                saturated[n_acc] = sat
                heights[n_acc] = pz_trap_height(x, p, pre, post, en_L, en_G, search, tau, s_buf, c_buf)
                n_acc += 1

    # Each pulse is masked until its tail has decayed below ~noise, i.e. for tau * ln(amplitude / sigma_raw).
    keep = np.ones(n, dtype=np.bool_)
    m4 = (n - 1) // 4
    if m4 > 10:
        d = np.empty(m4, dtype=np.float64)
        for k in range(m4):
            d[k] = abs(float(x[4 * k + 1]) - float(x[4 * k]))
        sig_raw = max(1.4826 * np.median(d) / math.sqrt(2.0), 0.5)
    else:
        sig_raw = max(rms / math.sqrt(2.0 * trig_L), 0.5)
    t_eff = tau if tau > 0 else float(post)
    for j in range(n_all):
        p = all_onsets[j]
        lo = max(p - 30, 0)
        ref = float(x[lo])
        amp = 0.0
        clipped = False
        for k in range(p, min(p + trig_L + 30, n)):
            d = abs(float(x[k]) - ref)
            if d > amp:
                amp = d
            if x[k] >= sat_hi or x[k] <= sat_lo:
                clipped = True
        if clipped:  # the true amplitude is unknown, so use the longest mask
            tail = int(25 * t_eff)
        else:
            tail = int(t_eff * math.log(max(4.0 * amp / sig_raw, 2.0))) + 30  # residual < sigma_raw/4
            tail = min(tail, int(25 * t_eff))
        hi = min(p + tail, n)
        for k in range(lo, hi):
            keep[k] = False
    s1 = 0.0
    s2 = 0.0
    cnt = 0
    for k in range(new_start, n):
        if keep[k]:
            v = float(x[k])
            s1 += v
            s2 += v * v
            cnt += 1
    n_new = n - new_start
    if cnt >= 100:
        mean = s1 / cnt
        std = math.sqrt(max(s2 / cnt - mean * mean, 0.0))
    else:
        mean = np.nan
        std = np.nan
    frac = cnt / n_new if n_new > 0 else 0.0
    return n_acc, thr, rms, mean, std, frac, last_i + off, n_all


@njit(cache=True, nogil=True, parallel=True)
def process_block(data, accept_lo, accept_hi, new_start, last_onset, active, trig_L, trig_G, sigma_mult,
                  noise_iters, dead, en_L, en_G, pre, post, tau, max_trig,
                  sat_lo=float(INT16_MIN), sat_hi=float(INT16_MAX)):
    nch = data.shape[0]
    onsets = np.zeros((nch, max_trig), dtype=np.int64)
    heights = np.zeros((nch, max_trig), dtype=np.float64)
    saturated = np.zeros((nch, max_trig), dtype=np.bool_)
    n_trig = np.zeros(nch, dtype=np.int64)
    thresholds = np.full(nch, np.nan)
    noise = np.full(nch, np.nan)
    bmean = np.full(nch, np.nan)
    bstd = np.full(nch, np.nan)
    bfrac = np.zeros(nch)
    new_last = last_onset.copy()
    all_onsets = np.zeros((nch, data.shape[1] // max(dead, 1) + 2), dtype=np.int64)
    n_all = np.zeros(nch, dtype=np.int64)
    for c in prange(nch):
        if not active[c]:
            continue
        r = process_channel(data[c], accept_lo, accept_hi, new_start, last_onset[c], trig_L, trig_G,
                            sigma_mult, noise_iters, dead, en_L, en_G, pre, post, tau[c], max_trig,
                            onsets[c], heights[c], saturated[c], all_onsets[c], sat_lo, sat_hi)
        n_trig[c] = r[0]
        thresholds[c] = r[1]
        noise[c] = r[2]
        bmean[c] = r[3]
        bstd[c] = r[4]
        bfrac[c] = r[5]
        new_last[c] = r[6]
        n_all[c] = r[7]
    return n_trig, onsets, heights, saturated, thresholds, noise, bmean, bstd, bfrac, new_last, n_all, all_onsets


# ---------------------------------------------------------------------------------------------------------
# Optimum filter (see optimum_filter.py for how the kernels are built)

OF_OK, OF_PILEUP, OF_EDGE, OF_NONE = 0, 1, 2, 3   # what the optimum filter did with each event


@njit(cache=True, nogil=True, parallel=True)
def of_gather(data, ev_c, ev_p, pre_of, N, out):
    """Copies each event's OF window, data[c, p - pre_of : p - pre_of + N] minus its mean, into a row of out."""
    for e in prange(ev_c.shape[0]):
        ws = ev_p[e] - pre_of
        x = data[ev_c[e]]
        mean = 0.0
        for m in range(N):
            mean += float(x[ws + m])
        mean /= N
        for m in range(N):
            out[e, m] = float(x[ws + m]) - mean


@njit(cache=True, nogil=True, parallel=True)
def of_refine(V, A, kern, N, S, lag_lo, amp_out, lag_out, edge_out):
    """Finds each event's peak of A(t) below one sample, from its integer-lag values A[e, r] (lag r + lag_lo).

    A parabola through the best integer lag and its neighbours predicts where the peak is.
    """
    n_lag = A.shape[1]
    h0 = N // 2 - lag_lo   # so that grid point g reads lag lag_lo + g/S
    for e in prange(V.shape[0]):
        r = 0
        for q in range(1, n_lag):
            if A[e, q] > A[e, r]:
                r = q
        edge_out[e] = r == 0 or r == n_lag - 1
        delta = 0.0
        if 0 < r < n_lag - 1:
            y0, y1, y2 = A[e, r - 1], A[e, r], A[e, r + 1]
            den = y0 - 2.0 * y1 + y2
            if den < 0:
                delta = min(max(0.5 * (y0 - y2) / den, -0.5), 0.5)
        g = int(np.floor((r + delta) * S + 0.5))   # grid index, in 1/S samples from lag_lo
        g_lo = (r - 1) * S if r > 0 else 0         # keep the walk within one sample of the best integer lag
        g_hi = (r + 1) * S if r < n_lag - 1 else r * S
        g = min(max(g, g_lo + 1), g_hi - 1) if g_hi - g_lo >= 2 else g_lo
        ym = _of_at(V, e, kern, g - 1, S, h0, N) if g - 1 >= g_lo else -1e300
        yc = _of_at(V, e, kern, g, S, h0, N)
        yp = _of_at(V, e, kern, g + 1, S, h0, N) if g + 1 <= g_hi else -1e300
        for _ in range(2 * S):
            if ym > yc and g - 1 > g_lo:
                g -= 1
                yp, yc = yc, ym
                ym = _of_at(V, e, kern, g - 1, S, h0, N)
            elif yp > yc and g + 1 < g_hi:
                g += 1
                ym, yc = yc, yp
                yp = _of_at(V, e, kern, g + 1, S, h0, N)
            else:
                break
        amp = yc
        frac = 0.0
        if ym > -1e299 and yp > -1e299:
            den = ym - 2.0 * yc + yp
            if den < 0:
                frac = 0.5 * (ym - yp) / den
                amp = yc - 0.25 * (ym - yp) * frac
        amp_out[e] = amp
        lag_out[e] = (g + frac) / S


@njit(cache=True, nogil=True)
def _of_at(V, e, kern, g, S, h0, N):
    """A for event e at grid point g, in 1/S samples from the first lag searched (h0 = N//2 - lag_lo)."""
    kk = g // S
    ff = g - kk * S
    start = h0 - kk
    s = 0.0
    for m in range(N):
        s += V[e, m] * kern[ff, start + m]
    return s


@njit(cache=True, nogil=True)
def of_pileup(ev_c, ev_p, pre_of, N, n_all, all_onsets):
    """True for events with another trigger from pre_of before their OF window to the window's end."""
    out = np.zeros(ev_c.shape[0], dtype=np.bool_)
    for e in range(ev_c.shape[0]):
        c = ev_c[e]
        p = ev_p[e]
        lo = p - 2 * pre_of
        hi = p - pre_of + N
        trig = all_onsets[c]
        k = np.searchsorted(trig[:n_all[c]], lo)
        while k < n_all[c] and trig[k] < hi:
            if trig[k] != p:
                out[e] = True
                break
            k += 1
    return out


@njit(cache=True, nogil=True)
def multiplicity(times, channels, window, nch):
    """For time-sorted events, returns the number of distinct channels within ±window of each one."""
    n = times.shape[0]
    out = np.zeros(n, dtype=np.int64)
    counts = np.zeros(nch, dtype=np.int64)
    distinct = 0
    lo = 0
    hi = 0
    for i in range(n):
        t = times[i]
        while hi < n and times[hi] <= t + window:
            if counts[channels[hi]] == 0:
                distinct += 1
            counts[channels[hi]] += 1
            hi += 1
        while times[lo] < t - window:
            counts[channels[lo]] -= 1
            if counts[channels[lo]] == 0:
                distinct -= 1
            lo += 1
        out[i] = distinct
    return out


def rising_edges(ttl: np.ndarray, previous_last: int | None = None) -> np.ndarray:
    """Returns the indices where a 0/1 TTL goes from 0 to 1. ``previous_last`` is the previous block's last sample."""
    t = (np.asarray(ttl) > 0).astype(np.int8)
    if previous_last is not None:
        t = np.concatenate(([1 if previous_last > 0 else 0], t))
        return np.nonzero(np.diff(t) == 1)[0]
    return np.nonzero(np.diff(t) == 1)[0] + 1


def nearest_distance(events: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Returns the distance from each event to the nearest edge (or a large number if there are no edges)."""
    if edges.size == 0:
        return np.full(events.shape, np.iinfo(np.int64).max // 4, dtype=np.int64)
    idx = np.searchsorted(edges, events)
    lo = edges[np.clip(idx - 1, 0, edges.size - 1)]
    hi = edges[np.clip(idx, 0, edges.size - 1)]
    return np.minimum(np.abs(events - lo), np.abs(hi - events))


def estimate_decay_time(avg: np.ndarray, pre: int) -> float:
    """Fits the decay constant (in samples) of an averaged, onset-aligned pulse. Gives NaN if there's no good fit."""
    if avg.size == 0 or not np.all(np.isfinite(avg)):
        return np.nan
    base = np.mean(avg[: max(pre - 20, 10)])
    y = avg - base
    seg = y[pre: pre + 60]
    if seg.size == 0:
        return np.nan
    k0 = pre + int(np.argmax(seg))
    peak = y[k0]
    if peak <= 0:
        return np.nan
    k = np.arange(k0 + 15, y.size)
    sel = k[(y[k] > 0.05 * peak)]
    if sel.size < 20:
        return np.nan
    slope, _ = np.polyfit(sel, np.log(y[sel]), 1)
    return -1.0 / slope if slope < 0 else np.nan
