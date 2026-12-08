# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-12-08

First public release.

### Added

- `audit` / `audit_path()` — unique colour count, per-axis modal pitch, pitch
  share, 1-pixel run ratio, saturated-pixel count, and a three-way verdict:
  `true-grid`, `native-grid`, or `pixel-styled-illustration`.
- `run_stats()` — vectorised colour run-length encoding that seeds a boundary at
  the start of every line, so flat rows never merge across the axis.
- `to_size()` — single-resample output at an exact target size.
- `snap_grid()` — BOX downscale to a base grid followed by whole-step NEAREST
  upscale, for deliberately coarse output.
- `quantize()` — palette reduction that returns a `Guard` reporting saturated
  colour survival, so accent loss is visible instead of silent.
- `pxgrid` CLI with `audit` and `normalize`, `--json`, `--expect-grid`, and
  `--strict` exit codes for use as a pipeline gate.
- 22 unit tests covering run-length edge cases, pitch recovery at 2/3/5/8/12×,
  verdict boundaries, and block alignment of grid output.

### Notes

- Verdict thresholds are calibrated against generative pixel-styled output.
  On a 15-frame 2720×1530 set, consistent-grid images scored a pitch share of
  0.9–1.0 while pixel-styled illustrations scored 0.11–0.23.
- Palette quantisation to 48 or 64 colours was measured deleting a small
  saturated accent entirely. `quantize()` reports this; it does not prevent it.
