Optimum-filter products ([processing] pulse_height = "optimum_filter").

These are copies from OptimumFilter/outputs/saler_bundle_20261203, made with saler_of from the
2026-12-03 DAQ test at 4 MS/s.

  s2_template_ch32_4096.npz   ch32 pulse template. The default for every pixel.
  s2_psd_ch32.npz             ch32 laser-off noise PSD (key psd_off_4096)
  s3_template_ch0_5600.npz    ch0 template, only valid while ch0's parasitic junction is in its LOW
                              state, so it isn't used by default
  s3_psd_ch0.npz              ch0 laser-off noise PSD (key psd_off_5600)

To use new products (e.g. measured at 1 MS/s, or one per pixel), build them with saler_of, put the
.npz files in here and point [optimum_filter] in your config at them. Products at a higher sample
rate than the data get resampled, as long as the ratio is an integer (e.g. 4 MS/s products on 1 MS/s data).
