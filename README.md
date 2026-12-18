# SALER data reduction (TDMS → reduced data)

This is the middle part of the SALER online monitor, without the GUI. It takes the TDMS files the DAQ writes and turns them into what the monitor shows on screen: a list of triggered events with pulse heights and tags, trends against time (FWHM, trigger level, baseline, rates, decay time) and the spectra. The code in `saler_monitor/` is the same code the monitor runs (same package name, same files), so a fix in one can be copied straight into the other. I only left out the GUI, the Windows packaging and the installer checks.

`reduce_run.py` runs a folder of DAQ files through it offline and saves everything to one `.npz` file. If you'd rather call it from your own code, `reduce_run.reduce_run(cfg)` returns the same thing as a dict.

## Setup

It needs Python 3.11 or newer and three packages:

```
pip install -r requirements.txt
```

I've been running it with Python 3.11, numpy 2.4, scipy 1.17 and numba 0.68. The DSP is compiled with numba the first time it runs, so the first run takes ~20 s longer than the ones after it (the compiled code is cached next to the source).


## Running it

```
python reduce_run.py --data-dir <folder with the TDMS files> --out run_reduced.npz --config config/pxie4311.toml
```

- `--config` layers a TOML file over `config/default.toml`, and you can give it more than once. `config/pxie4311.toml` is the real setup (two DAQ cards, 32 channels each). For the 2026-12-02 ExampleData, which went through the old v1 adapter board, add `--config config/example_data.toml` after it. `config/laser_20261203.toml` is for the 2026-12-03 laser run.
- `--pulse-height optimum_filter` swaps the trapezoid heights for optimum-filter amplitudes (see below). The default is the trapezoid.
- `--trend-interval 10` sets the seconds of DAQ time per trend point (the default is 10 s).

It goes through every file set in the folder, oldest first, and stops at the end. A file set is all the files that share one time-stamp prefix (one per card, plus the TTL files). It only reads a set once none of its files has been modified for `[daq] file_quiet_minutes` (1 min), so pointing it at a folder the DAQ is still writing into is safe, though it will wait for the current set to close. Unlike the monitor, it never skips data to keep up.

All the parameters (filter lengths, thresholds, dead time, the wiring, the spectrum binning) are in `config/default.toml`, with a comment on each one. Times are in µs or s there and get converted to samples for whatever sample rate the files say they were taken at.

## What's in the output

Load it with `z = np.load("run_reduced.npz")`.

**Events** (one entry per accepted trigger):
- `events_t`: time in epoch seconds
- `events_channel`: pixel, 0 to 63
- `events_ph_V`: pulse height in volts (trapezoid height, or OF amplitude in optimum-filter mode)
- `events_category`: 0 = laser, 1 = beam on, 2 = beam off (physics), 3 = high multiplicity (names in `category_names`)
- `events_saturated`: the waveform hit the ADC rail, so its height doesn't mean much (the monitor puts these in the overflow)
- `events_of_flag`: 0 = OF fit, 1 = piled up (trapezoid fallback, see below), 2 = OF peak at the edge of its search window, 3 = no OF (trapezoid mode)

**Trends** (one row per trend interval, one column per pixel):
- `trend_t`: interval midpoints in seconds from `trend_t0_epoch` (the first event), and `trend_beam_frac`, the fraction of each interval with the beam on
- `trend_fwhm_V`, `trend_trigger_V`, `trend_baseline_V`, `trend_baseline_std_V`: in volts (the GUI shows them in µV)
- `trend_rate_laser_Hz`, `trend_rate_beam_Hz`, `trend_rate_physics_Hz`, `trend_rate_highmult_Hz`: the beam-on rate is NaN in intervals without enough beam-on time, and the physics rate the same for beam-off
- `trend_decay_us`: the decay time each pixel's energy filter is using

**Spectra:** `spectrum_counts` has shape (channel, category, bin) with edges `spectrum_edges_V`, and `spectrum_overflow` has shape (channel, category). These are cumulative over the whole run. In the GUI, "Sum of shown channels" is just `spectrum_counts[chans].sum(axis=0)`. The range is set automatically from the first few trend intervals so that it covers the laser comb and the recoils, while the implants (volts) go to the overflow. `[spectra] range_V = [low, high]` fixes it instead. The event list has everything anyway if you want to bin it yourself.

**Also:** `tau_us`, `fs_Hz`, `volts_per_count`, the log messages (`messages`), the full configuration that was used (`config_json`), and in optimum-filter mode `of_counts` (events per flag) and `of_ratio` (OF/trapezoid per pixel).

For example, the laser spectrum of pixel 32:

```python
import numpy as np
z = np.load("run_reduced.npz")
sel = (z["events_channel"] == 32) & (z["events_category"] == 0) & ~z["events_saturated"]
h, edges = np.histogram(z["events_ph_V"][sel] * 1e3, bins=500)   # in mV
```

## How each quantity is computed

The data come in as blocks of 0.25 s of DAQ time. Each block carries over enough samples from the one before it that every pulse gets its full window, and every pulse comes out exactly once.

- **Trigger:** the same fast trapezoid (`fastTrap`) as the offline analysis, with the threshold at 5× the two-pass iterative RMS of the filtered trace (`fastTrapSTD`). That RMS gets inflated by pulses (more so with the beam on), but I kept it so the threshold matches the offline one exactly. Dead time is 160 µs after each trigger.
- **Pulse height (trapezoid):** a pole-zero-corrected trapezoid, 52 µs peaking and 12 µs gap. The decay time for the pole-zero is measured continuously for each pixel from averaged laser pulses.
- **Pulse height (optimum filter):** with `--pulse-height optimum_filter`, the amplitude comes from the same optimum filter as saler_of (Golwala's thesis, App. B, DC bin dropped), using the template and noise PSD saler_of built from the 2026-12-03 laser run. Copies are in `of_products/`, and its README.txt says where they came from. Every pixel uses ch32's template and PSD unless `[optimum_filter.channels]` gives it its own. Instead of two FFTs per event, the filter is precomputed as kernels in time. One matrix product covers every integer lag of every event, and a 1/8-sample grid then refines each peak. On the 2026-12-03 run, ch32's amplitudes agree with saler_of's own fits to 0.007 mV, with σ_A = 0.098 mV. The products were taken at 4 MS/s. They get resampled automatically for 1 MS/s data, though a template and PSD measured at 1 MS/s would be better. Rates that aren't an integer fraction of 4 MS/s (like the mock's 1.25 MS/s) fall back to the trapezoid, and the log says so.
- **Pile-up in OF mode:** an event with another trigger anywhere from one OF pre-trigger before its window to the end of the window is flagged as piled up. It keeps its trapezoid height, multiplied by that pixel's OF/trapezoid ratio (measured from its clean events), so the spectra stay on one scale. With the laser at ~670 Hz and a 1 ms window, a lot of physics events end up there. A joint fit to the known laser-TTL times would be the next step.
- **FWHM:** a Gaussian fit to the largest peak of each pixel's laser spectrum in that trend interval, in volts (`processing/laser.py`). It needs at least 200 laser events in the interval. We used to fit the whole comb for an eV scale, but the extra peaks from the UV laser made the spacing lock onto the wrong value, so now it only fits one peak, which doesn't need the spacing. So it's for watching the resolution change rather than a calibrated number. There's no eV scale, and which photon number ends up the largest peak depends on the laser intensity. I've also seen it jump to a much wider value for a single interval on a couple of channels, which I haven't tracked down yet.
- **Baseline:** the mean and RMS of the raw trace, with each pulse masked out for τ·ln(4A/σ) after it.
- **Laser tag:** a trigger within 160 µs of a rising edge on the laser TTL. **Beam on/off** comes from the beam TTL. How that gets to disk on SALER is still open, so for now it assumes a `<prefix>_Beam_A.tdms` file (int8).
- **High multiplicity:** at least 3 pixels triggering within 25 µs.

## Where things are

```
reduce_run.py      the offline driver (the monitor's live version is saler_monitor/processing/engine.py)
saler_monitor/
  config.py        loads config/default.toml plus overrides; converts µs to samples
  acquisition/     tdms_format.py (TDMS parsing), tdms_stream.py (incremental reader),
                   run_watcher.py (finds file sets, wiring/adapter maps, TTLs, hands out blocks)
  processing/      dsp.py (numba kernels: trigger, trapezoid, baseline, OF evaluation),
                   optimum_filter.py (loads the OF products, builds the kernels),
                   processor.py (block → events, tagging, carry-over; trend accumulator),
                   laser.py (the FWHM fit), engine.py (the monitor's background thread)
  state/store.py   time-bucketed spectra and the trend history
  mock/            the practice DAQ: synthetic 64-pixel data, or a byte-for-byte replay of real files
config/            default.toml (every parameter, commented) and the per-setup overrides
of_products/       optimum-filter template + PSD (2026-12-03)
```

If you want data to try it on without the DAQ, `python -m saler_monitor.mock --out practice_data --realtime-factor 0.1 --duration 60` writes 6 s of synthetic 64-pixel data (laser comb, beam cycle, implants and decays) in the same format, over 1 min of wall time. Be careful with the disk, though, since it's ~160 MB per second of DAQ time, the same as the real DAQ (`--duration` counts wall seconds, and `--realtime-factor` is DAQ seconds per wall second). Run `python -m saler_monitor.mock --help` for the other options. Those files are flagged as practice data in their TDMS properties.
