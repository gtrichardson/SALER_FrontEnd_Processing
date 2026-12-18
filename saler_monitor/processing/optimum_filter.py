"""Optimum-filter pulse heights for the monitor, built from saler_of's template and noise PSD files.

This follows saler_of's OptimumFilter (Golwala 2000, App. B): K = conj(s~)/J with the DC bin dropped,
and A(lag) = irfft(K . rfft(v)) / norm, 

We read the .npz files directly rather than importing saler_of, so the monitor
doesn't depend on that repo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import PROJECT_DIR


@dataclass
class OFKernels:
    kernels: np.ndarray      # (n_prod, S, 2*N_max): per product, the S sub-sample kernels (see build_kernels)
    prod_N: np.ndarray       # (n_prod,) window length of each product [samples]
    prod_pre: np.ndarray     # (n_prod,) template onset within the window [samples]
    sigma_A: np.ndarray      # (n_prod,) expected amplitude resolution (Golwala B.1), in the PSD's units (mV)
    chan_prod: np.ndarray    # (nch,) which product each channel uses, -1 = trapezoid only
    hint: int                # onset search margin [samples]
    S: int                   # sub-sample steps per sample
    lag_lo: int = 0          # onset search range relative to the trigger's onset [samples]
    lag_hi: int = 0
    W: list = field(default_factory=list)  # per product, (n_lags, N) integer-lag kernels for the matrix product
    names: list = field(default_factory=list)      # product labels, for the status line
    messages: list = field(default_factory=list)   # anything worth reporting (resampling, problems)

    @property
    def max_pre(self) -> int:
        used = np.unique(self.chan_prod[self.chan_prod >= 0])
        return int(self.prod_pre[used].max()) if used.size else 0

    @property
    def max_post(self) -> int:
        used = np.unique(self.chan_prod[self.chan_prod >= 0])
        return int((self.prod_N - self.prod_pre)[used].max()) if used.size else 0

    @property
    def lag_reach(self) -> int:
        """How far (in samples) the search can move the window from the trigger's onset."""
        return max(abs(self.lag_lo), abs(self.lag_hi)) + 1

    def summary(self) -> str:
        nch = self.chan_prod.size
        parts = []
        for i, name in enumerate(self.names):
            n = int(np.count_nonzero(self.chan_prod == i))
            if n:
                parts.append(f"{n} ch {name}")
        n_none = int(np.count_nonzero(self.chan_prod < 0))
        if n_none:
            parts.append(f"{n_none} ch trapezoid (no OF products)")
        return ", ".join(parts) if parts else f"none of the {nch} channels has OF products"


def sided_weights(N: int) -> np.ndarray:
    """One-sided to two-sided weights on the rfft grid: 2, except DC (and Nyquist for even N), which are 1."""
    w = np.full(N // 2 + 1, 2.0)
    w[0] = 1.0
    if N % 2 == 0:
        w[-1] = 1.0
    return w


def _scalar(z, key):
    return float(np.asarray(z[key]).reshape(()))


def load_product(template_path, psd_path, psd_key: str, fs_data: float):
    """Reads a template and a one-sided PSD and puts them on the data's sample rate. """
    from scipy.signal import resample_poly

    zt = np.load(template_path, allow_pickle=False)
    zp = np.load(psd_path, allow_pickle=False)
    tpl = np.asarray(zt["template"], dtype=float)
    fs_p = _scalar(zt, "fs")
    t0 = _scalar(zt, "template_t0")
    psd = np.asarray(zp[psd_key], dtype=float)
    if "fs" in zp.files and abs(_scalar(zp, "fs") - fs_p) > 1e-6 * fs_p:
        raise ValueError(f"{Path(psd_path).name} is at {_scalar(zp, 'fs') / 1e6:g} MS/s but the template "
                         f"is at {fs_p / 1e6:g} MS/s")
    N = tpl.size
    if psd.size != N // 2 + 1:
        raise ValueError(f"{Path(psd_path).name}[{psd_key}] has {psd.size} bins; the {N}-sample template "
                         f"needs {N // 2 + 1}")
    J = psd / sided_weights(N)  # two-sided, on the products' own grid
    ratio = fs_p / fs_data
    r = int(round(ratio))
    if abs(ratio - r) > 1e-6 or r < 1:
        raise ValueError(f"the products are at {fs_p / 1e6:g} MS/s and the data at {fs_data / 1e6:g} MS/s; "
                         f"we can only resample by an integer factor")
    msg = None
    if r > 1:
        if N % r:
            raise ValueError(f"the {N}-sample template doesn't divide into {r} for resampling")
        tpl = resample_poly(tpl, 1, r)
        tpl = tpl / tpl.max()  # keep "peak = 1", so the amplitude is still about the pulse height
        N //= r
        J = J[: N // 2 + 1].copy()
        msg = (f"resampled from {fs_p / 1e6:g} to {fs_data / 1e6:g} MS/s (a template and PSD measured at "
               f"{fs_data / 1e6:g} MS/s would be better)")
    pre = int(round(t0 * fs_data))
    return tpl, J, pre, r, msg


def build_kernels(tpl: np.ndarray, J: np.ndarray, S: int):
    """Returns (kernels (S, 2N), norm, sigma_A factor) for a template and two-sided J on the data's grid.
    """
    N = tpl.size
    s_t = np.fft.rfft(tpl) / N
    J = J.astype(float).copy()
    J[0] = np.inf
    if np.any(J[1:] <= 0) or not np.all(np.isfinite(J[1:])):
        raise ValueError("the PSD has to be positive and finite at every non-DC frequency")
    w = sided_weights(N)
    w[0] = 0.0
    K = np.conj(s_t) / J
    K[0] = 0.0
    norm = float(np.sum(w * np.abs(s_t) ** 2 / J))
    omega = 2 * np.pi * np.fft.rfftfreq(N)  # [rad/sample]
    out = np.empty((S, 2 * N))
    i = np.arange(2 * N)
    for f in range(S):
        g = np.fft.irfft(K * np.exp(1j * omega * (f / S)), n=N) / norm   # A(k + f/S) = sum_m g[(k-m) % N] v[m]
        out[f] = g[(N // 2 - i) % N]                                    # so kernels[f][m - k + N//2] = g[k - m]
    return out, norm


def load_products(cfg: dict, fs: float, n_channels: int) -> OFKernels:
    """Builds the OF kernels for every channel from the [optimum_filter] section of the config.

    The onset search runs from hint before the trigger's onset to the trigger's peaking time plus hint
    after it.
    """
    oc = cfg.get("optimum_filter", {})
    S = max(int(oc.get("subsample_steps", 8)), 1)
    hint = max(int(round(float(oc.get("hint_halfwidth_us", 5.0)) * 1e-6 * fs)), 1)
    trig_L = max(1, int(round(float(cfg["processing"]["trigger_peaking_us"]) * 1e-6 * fs)))
    lag_lo, lag_hi = -hint, trig_L + hint
    base = Path(oc.get("products_dir", "of_products")).expanduser()
    base = base if base.is_absolute() else PROJECT_DIR / base
    default = oc.get("default") or None
    per_chan = {int(k): v for k, v in (oc.get("channels") or {}).items()}
    specs, chan_spec = [], np.full(n_channels, -1, dtype=np.int64)
    for c in range(n_channels):
        spec = per_chan.get(c, default)
        if not spec:
            continue
        key = (spec["template"], spec["psd"], spec.get("psd_key", "psd"))
        if key not in specs:
            specs.append(key)
        chan_spec[c] = specs.index(key)

    messages, kernels, Ns, pres, sig, names = [], [], [], [], [], []
    good = np.zeros(len(specs), dtype=bool)
    for i, (tname, pname, pkey) in enumerate(specs):
        name = Path(tname).stem
        try:
            tpl, J, pre, _r, msg = load_product(base / tname, base / pname, pkey, fs)
            if not 0 < pre < tpl.size or tpl.size <= 2 * (lag_hi - lag_lo) + 4:
                raise ValueError(f"onset {pre} doesn't fit in the {tpl.size}-sample window")
            kern, norm = build_kernels(tpl, J, S)
        except (OSError, KeyError, ValueError) as exc:
            messages.append(f"Optimum filter: can't use {tname} / {pname}[{pkey}] ({exc}); those channels "
                            f"use the trapezoid")
            kernels.append(np.zeros((S, 2)))
            Ns.append(1), pres.append(0), sig.append(np.nan), names.append(name)
            continue
        good[i] = True
        if msg:
            messages.append(f"Optimum filter: {name} {msg}")
        kernels.append(kern)
        Ns.append(tpl.size), pres.append(pre), names.append(name)
        sig.append(1.0 / np.sqrt(tpl.size / fs * norm))
    chan_prod = chan_spec.copy()
    for i in np.flatnonzero(~good):
        chan_prod[chan_prod == i] = -1  # products we couldn't load: those channels fall back to the trapezoid
    n_max = max([k.shape[1] for k in kernels] + [2])
    stack = np.zeros((max(len(kernels), 1), S, n_max))
    for i, k in enumerate(kernels):
        stack[i, :, : k.shape[1]] = k
    return OFKernels(kernels=stack, prod_N=np.array(Ns or [1], dtype=np.int64),
                     prod_pre=np.array(pres or [0], dtype=np.int64), sigma_A=np.array(sig or [np.nan]),
                     chan_prod=chan_prod, hint=hint, S=S, names=names, messages=messages,
                     lag_lo=lag_lo, lag_hi=lag_hi,
                     W=[_lag_matrix(k, n, lag_lo, lag_hi) for k, n in zip(kernels, Ns)])


def _lag_matrix(kern: np.ndarray, N: int, lag_lo: int, lag_hi: int) -> np.ndarray:
    """Rows are the integer-lag kernels for lags lag_lo..lag_hi, so A = V @ W.T for windows V."""
    if N <= 1:
        return np.zeros((0, 1))
    h0 = N // 2
    # float32 for speed. The amplitudes still agree with saler_of to a small fraction of sigma_A
    return np.ascontiguousarray(np.stack([kern[0, h0 - lag:h0 - lag + N] for lag in range(lag_lo, lag_hi + 1)]),
                                dtype=np.float32)


def of_heights(of: OFKernels, data: np.ndarray, n_trig, onsets, n_all, all_onsets, batch: int = 2048):
    """OF amplitudes (raw counts) and flags (dsp.OF_*) for every accepted trigger, shaped like ``onsets``."""
    from . import dsp

    amps = np.full(onsets.shape, np.nan)
    flags = np.full(onsets.shape, dsp.OF_NONE, dtype=np.int8)
    rows, cols = np.nonzero(np.arange(onsets.shape[1])[None, :] < n_trig[:, None])
    q_of = of.chan_prod[rows]
    for q in np.unique(q_of[q_of >= 0]):
        sel = q_of == q
        ev_c, ev_k = rows[sel].astype(np.int64), cols[sel]
        ev_p = onsets[ev_c, ev_k]
        N, pre = int(of.prod_N[q]), int(of.prod_pre[q])
        reach = max(-of.lag_lo, of.lag_hi) + 1
        fits = (ev_p - pre - reach >= 0) & (ev_p - pre + N + reach <= data.shape[1])
        ev_c, ev_k, ev_p = ev_c[fits], ev_k[fits], ev_p[fits]
        if ev_c.size == 0:
            continue
        piled = dsp.of_pileup(ev_c, ev_p, pre, N, n_all, all_onsets)
        kern = np.ascontiguousarray(of.kernels[q, :, :2 * N])
        for b in range(0, ev_c.size, batch):
            s = slice(b, b + batch)
            V = np.empty((ev_c[s].size, N), dtype=np.float32)
            dsp.of_gather(data, ev_c[s], ev_p[s], pre, N, V)
            A = V @ of.W[q].T
            amp = np.empty(V.shape[0])
            lag = np.empty(V.shape[0])
            edge = np.empty(V.shape[0], dtype=np.bool_)
            dsp.of_refine(V, A, kern, N, of.S, of.lag_lo, amp, lag, edge)
            fl = np.where(piled[s], dsp.OF_PILEUP, np.where(edge, dsp.OF_EDGE, dsp.OF_OK)).astype(np.int8)
            amps[ev_c[s], ev_k[s]] = amp
            flags[ev_c[s], ev_k[s]] = fl
    return amps, flags

