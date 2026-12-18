"""Analytic SALER STJ-array waveforms, for PRACTICE DATA ONLY.

Taken mostly from Stephan's tutorial

  * Pulses: amplitude * (exp(-t/tau_decay) - exp(-t/tau_rise)), with tau_rise = 2 us
    and tau_decay of 80-140 us per pixel (Ta-like).
  * Laser: a TTL at ``laser_rate_hz``. The energy resolution is
    sigma_E^2 = sigma_el^2 + (F + 1 + 1/<n>) * eps * E, with F = 0.2, eps = 1.15 meV, and <n> = 5.
  * Beam cycle: the beam is on for ``beam_on_s`` and then off for ``beam_off_s`` (beam-gate TTL).
    While the beam is on, implantation pulses are recorded and there's a
    low-energy continuum.
  * Physics: two invented recoil lines (56.8 and 108.0 eV) on an exponential
    background. Their rate follows the implanted population N (dN/dt = R_on - lambda N)
    with a 1.5 s half-life.
  * Substrate (high-multiplicity) events: 2 Hz across the array, where 8-40 pixels each get a few eV.
  * Detector problems to test the GUI: two dead pixels, one with 50 kHz pickup,
    three whose noise rises over time (to mimic flux trapping), and a slow baseline drift.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from ..processing.laser import SALER_PHOTON_EV as PHOTON_EV  # the same laser the monitor assumes
EPS_EV = 1.15e-3
FANO_EFF = 0.2 + 1.0 + 1.0 / 5.0


@dataclass
class SynthConfig:
    n_channels: int = 64
    fs: float = 1.25e6
    counts_per_eV: float = 3.0          # about 0.9 mV/eV at 0.305 mV/count
    raw_noise_counts: float = 6.0       # typical white noise per sample
    laser_rate_hz: float = 500.0
    laser_delay_us: float = 8.0
    beam_on_s: float = 4.0
    beam_off_s: float = 4.0
    implant_rate_hz: float = 3.0        # per pixel, while the beam is on
    scatter_rate_hz: float = 15.0       # low-energy beam-correlated continuum, per pixel
    physics_rate_max_hz: float = 40.0   # per pixel at saturation activity
    half_life_s: float = 1.5
    ambient_rate_hz: float = 2.0
    substrate_rate_hz: float = 2.0
    dead_channels: tuple = (13, 50)
    pickup_channels: tuple = (27,)
    degrading_channels: tuple = (5, 38, 61)
    degrade_per_minute: float = 0.06    # fractional noise increase per DAQ minute
    seed: int = 12345


class SyntheticSTJArray:
    def __init__(self, cfg: SynthConfig | None = None):
        self.cfg = c = cfg or SynthConfig()
        self.rng = np.random.default_rng(c.seed)
        n = c.n_channels
        r = self.rng
        self.t_samples = 0  # samples generated so far
        self.gain = c.counts_per_eV * r.normal(1.0, 0.08, n)
        self.tau_decay = r.uniform(80e-6, 140e-6, n) * c.fs
        self.tau_rise = 2e-6 * c.fs
        self.mu_photons = r.uniform(4.0, 10.0, n)
        self.sigma_el_eV = r.uniform(0.25, 0.55, n)
        self.noise = c.raw_noise_counts * r.uniform(0.8, 1.3, n)
        self.offset = r.uniform(-1500, 1500, n)
        self.drift_per_s = r.normal(0, 3.0, n)
        self.phys_weight = r.uniform(0.6, 1.4, n)
        self.alive = np.ones(n, bool)
        self.alive[list(c.dead_channels)] = False
        self.zi = np.zeros((n, 2))
        self.N_implanted = 0.0  # relative activity, 0..1
        self._laser_phase = 0
        ad = np.exp(-1.0 / self.tau_decay)
        ar = np.exp(-1.0 / self.tau_rise)
        self.b = np.stack([np.zeros(n), ad - ar], axis=1)
        self.a = np.stack([np.ones(n), -(ad + ar), ad * ar], axis=1)

    @property
    def time_s(self) -> float:
        return self.t_samples / self.cfg.fs

    def _beam_gate(self, n: int) -> np.ndarray:
        c = self.cfg
        t = (self.t_samples + np.arange(n)) / c.fs
        period = c.beam_on_s + c.beam_off_s
        return ((t % period) < c.beam_on_s).astype(np.int8)

    def _resolution(self, E, ch):
        return np.sqrt(self.sigma_el_eV[ch] ** 2 + FANO_EFF * EPS_EV * np.maximum(E, 0))

    def generate(self, n: int):
        """Returns (signals (nch, n) int16, laser TTL (n,) int8, beam gate (n,) int8)."""
        c, r = self.cfg, self.rng
        nch = c.n_channels
        fs = c.fs
        dt = n / fs
        impulses = np.zeros((nch, n), dtype=np.float64)

        # The laser TTL and photon pulses
        period = int(round(fs / c.laser_rate_hz))
        first = (-self._laser_phase) % period
        edges = np.arange(first, n, period)
        self._laser_phase = (self._laser_phase + n) % period
        laser = np.zeros(n, np.int8)
        for e in edges:
            laser[e:e + 10] = 1
        delay = int(round(c.laser_delay_us * 1e-6 * fs))
        pos = edges + delay
        pos = pos[pos < n]
        if pos.size:
            nph = r.poisson(self.mu_photons[:, None], size=(nch, pos.size))
            E = nph * PHOTON_EV
            ch_idx = np.repeat(np.arange(nch)[:, None], pos.size, axis=1)
            Es = E + r.normal(size=E.shape) * self._resolution(E, ch_idx)
            Es[nph == 0] = 0.0
            impulses[:, pos] += Es * self.gain[:, None]

        gate = self._beam_gate(n)
        on_frac = gate.mean()
        lam = np.log(2) / c.half_life_s
        # Implanted population (relative units). A simple Euler step per block is fine since blocks are << T1/2
        N0 = self.N_implanted
        self.N_implanted = N0 + (on_frac * lam * 1.0 - lam * N0) * dt
        activity = 0.5 * (N0 + self.N_implanted)

        def poisson_times(rate, mask=None):
            k = r.poisson(rate * dt)
            t = r.integers(0, n, k)
            if mask is not None and k:
                t = t[mask[t] > 0]
            return t

        for ch in range(nch):
            if not self.alive[ch]:
                continue
            g = self.gain[ch]
            # Physics recoils (always there, and they follow the activity)
            t = poisson_times(c.physics_rate_max_hz * activity * self.phys_weight[ch])
            if t.size:
                u = r.random(t.size)
                E = np.where(u < 0.35, 56.8, np.where(u < 0.6, 108.0, r.exponential(45.0, t.size) + 5))
                E = E + r.normal(size=t.size) * self._resolution(E, ch)
                np.add.at(impulses[ch], t, E * g)
            # Beam implantation, which saturates
            t = poisson_times(c.implant_rate_hz, gate)
            if t.size:
                np.add.at(impulses[ch], t, r.uniform(2e4, 6e4, t.size))
            # The beam-correlated scatter continuum
            t = poisson_times(c.scatter_rate_hz, gate)
            if t.size:
                np.add.at(impulses[ch], t, (r.exponential(60.0, t.size) + 4) * g)
            # Ambient background
            t = poisson_times(c.ambient_rate_hz)
            if t.size:
                np.add.at(impulses[ch], t, (r.exponential(80.0, t.size) + 4) * g)

        # Substrate events, which hit many pixels at once
        k = r.poisson(c.substrate_rate_hz * dt)
        for t in r.integers(0, n - 2, k):
            npx = r.integers(8, 41)
            chs = r.choice(np.flatnonzero(self.alive), size=npx, replace=False)
            E = r.exponential(6.0, npx) + 3.0
            impulses[chs, t + r.integers(0, 2, npx)] += E * self.gain[chs]

        # Shape the pulses (the IIR filter keeps tails continuous across blocks)
        out = np.empty((nch, n), dtype=np.float64)
        for ch in range(nch):
            out[ch], self.zi[ch] = lfilter(self.b[ch], self.a[ch], impulses[ch], zi=self.zi[ch])

        # Noise, baseline and drift
        minutes = self.time_s / 60.0
        noise = self.noise.copy()
        noise[list(c.degrading_channels)] *= 1.0 + c.degrade_per_minute * minutes
        out += r.standard_normal((nch, n), dtype=np.float32) * noise[:, None]
        tt = (self.t_samples + np.arange(n)) / fs
        out += (self.offset + self.drift_per_s * self.time_s)[:, None]
        for ch in c.pickup_channels:
            out[ch] += 25.0 * np.sin(2 * np.pi * 50e3 * tt)
        out[~self.alive] = self.offset[~self.alive, None] + r.standard_normal((int((~self.alive).sum()), n)) * 2.0

        self.t_samples += n
        sig = np.clip(np.rint(out), -32768, 32767).astype(np.int16)
        return sig, laser, gate
