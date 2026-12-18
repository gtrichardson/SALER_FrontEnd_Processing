"""SALER's laser photon energy, and the FWHM of the largest laser peak.

The 262 nm laser gives a Poisson comb of photon peaks spaced by 4.73 eV.

The UV laser's extra peaks create issues fitting the comb,
so now we only fit the largest peak of the laser spectrum and report its FWHM in µV. It's a monitor of how the resolution changes, not a
calibrated number.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import OptimizeWarning, curve_fit

SALER_PHOTON_EV = 4.73  # 262 nm

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
MIN_PEAK_COUNTS = 10  # counts in the tallest (smoothed) bin before we trust where the peak is
MIN_PEAK_BINS = 3     # and its half-max width in bins
MAX_PEAK_IQR = 0.3    # and that width has to be under this fraction of the spectrum's interquartile range
MIN_FIT_SIGMA, MAX_FIT_SIGMA = 0.3, 2.0  # the fitted sigma has to stay within these factors of the half-max one


@dataclass
class PeakFit:
    fwhm_V: float = np.nan
    peak_V: float = np.nan
    n_events: int = 0
    ok: bool = False


def _gauss(x, a, mu, sigma):
    return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _half_max_width(h: np.ndarray, k: int) -> float:
    """Full width at half maximum (in bins, interpolated) of the peak at bin k of a smoothed histogram."""
    half = 0.5 * h[k]
    lo = k
    while lo > 0 and h[lo] > half:
        lo -= 1
    hi = k
    while hi < h.size - 1 and h[hi] > half:
        hi += 1
    if h[lo] > half or h[hi] > half:
        return np.nan  # the peak runs off the end of the histogram
    left = lo + (half - h[lo]) / (h[lo + 1] - h[lo])
    right = hi - (half - h[hi]) / (h[hi - 1] - h[hi])
    return right - left


def largest_peak_fwhm(ph_V: np.ndarray, min_events: int = 200) -> PeakFit:
    """FWHM of the tallest peak in a set of pulse heights.
    """
    ph = np.asarray(ph_V, dtype=float)
    ph = ph[np.isfinite(ph)]
    res = PeakFit(n_events=int(ph.size))
    if ph.size < min_events:
        return res
    # The central 99%, but no further than 5 IQR from the median, to keep stray implants out of the binning
    lo, q1, med, q3, hi = np.percentile(ph, [0.5, 25, 50, 75, 99.5])
    lo, hi = max(lo, med - 5 * (q3 - q1)), min(hi, med + 5 * (q3 - q1))
    if not hi > lo:
        return res
    for n_bins in (400, 200, 100, 50):
        h, edges = np.histogram(ph, bins=n_bins, range=(lo, hi))
        hs = gaussian_filter1d(h.astype(float), 1.0)
        k = int(np.argmax(hs))
        w_bins = _half_max_width(hs, k)
        # A single photon peak is much narrower than the whole comb, so a wider "peak" means the bins merged them
        if hs[k] >= MIN_PEAK_COUNTS and np.isfinite(w_bins) and w_bins >= MIN_PEAK_BINS \
                and w_bins * (edges[1] - edges[0]) < MAX_PEAK_IQR * (q3 - q1):
            break
    else:
        return res
    bw = edges[1] - edges[0]
    center = 0.5 * (edges[k] + edges[k + 1])
    fwhm0 = w_bins * bw
    f_lo, f_hi = center - 2 * fwhm0, center + 2 * fwhm0
    fh, fe = np.histogram(ph, bins=48, range=(f_lo, f_hi))
    fx = 0.5 * (fe[1:] + fe[:-1])
    sel = np.abs(fx - center) <= fwhm0
    if np.count_nonzero(fh[sel]) < 5:
        return res
    sigma0 = fwhm0 / FWHM_PER_SIGMA
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            # Fit unweighted first, then weighted by the fitted model
            p, _ = curve_fit(_gauss, fx[sel], fh[sel], p0=[fh[sel].max(), center, sigma0], maxfev=2000)
            for _ in range(2):
                w = np.sqrt(np.maximum(_gauss(fx[sel], *p), 0.5))
                p, _ = curve_fit(_gauss, fx[sel], fh[sel], p0=p, sigma=w, maxfev=2000)
    except (RuntimeError, ValueError):
        return res
    a, mu, sigma = p
    sigma = abs(sigma)
    # Keep the fit honest: it has to stay on this peak and roughly agree with the half-max width
    if a <= 0 or not (f_lo < mu < f_hi) or not (MIN_FIT_SIGMA * sigma0 < sigma < MAX_FIT_SIGMA * sigma0):
        return res
    res.fwhm_V = FWHM_PER_SIGMA * sigma
    res.peak_V = mu
    res.ok = True
    return res
