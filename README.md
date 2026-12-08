# pxgrid

**Audit and normalize AI-generated pixel-art frames for video pipelines.**

Know whether a frame is really drawn on a pixel grid *before* you resample it —
then get it to 1080p without turning crisp blocks into mush.

`0.1.0` · MIT · Python ≥ 3.10 · [Changelog](CHANGELOG.md)

---

## The problem

Image models produce "pixel art" that is usually not pixel art. It is a
high-resolution illustration wearing a pixel costume: tens of thousands of unique
colours, anti-aliased outlines, one-pixel noise everywhere.

Two things go wrong when you treat it as a grid:

1. **Nearest-neighbour downsampling mush.** Point-sampling a source that has no
   real block structure lands on arbitrary pixels, so block widths come out
   uneven and edges smear.
2. **Palette quantisation eats the accent.** A small saturated colour — the red
   notebook the whole video is built around, a traffic light, a neon sign — is a
   few hundred pixels out of 50,000. Median-cut spends its palette on the large
   flat areas and the accent disappears. Measured on a real frame set below: the
   red prop drops to **zero** surviving chromatic pixels at both 48 and 64
   colours.

`pxgrid` measures first, then resamples in a way that matches what the image
actually is.

## Measured on a real 15-frame music-video set

All frames were 2720×1530, produced for a 16-bit pixel-art MV:

| metric | range across 15 frames | reading |
|---|---|---|
| unique colours | 4,542 – 190,241 | smooth art, not a palette |
| modal pitch share | 11.4% – 22.7% | no consistent integer block size |
| 1-pixel runs | 36.6% – 79.5% | the "pixels" are noise, not blocks |
| verdict | `pixel-styled-illustration` × 15 | one smooth resample, never quantize |

A genuine ×8 upscale scores **0.9–1.0** on modal pitch share. Fake grids score
**0.1–0.25**. The two do not overlap, which is what makes the verdict usable as a
gate rather than a guess.

## Verdicts

| verdict | meaning | what to do |
|---|---|---|
| `true-grid` | consistent integer block size (pitch share ≥ 0.5) | nearest neighbour, whole steps only |
| `native-grid` | few colours, no upscale to undo | do not resample |
| `pixel-styled-illustration` | smooth art with a pixel look | one smooth resample; never quantize |

## Install

```bash
pip install -e .            # or: pip install pxgrid
```

Requires `numpy` and `Pillow`.

## CLI

```bash
# What is this frame, really?
pxgrid audit frames/

# frames/8380fb8a.png   2720x1530  colors 94162  pitch 2/2  1px 63.0%  chroma 2263625  pixel-styled-illustration  [one smooth resample, never quantize]

# Machine-readable
pxgrid audit frames/ --json

# Gate a batch: exit 1 unless every frame is a real grid
pxgrid audit frames/ --expect-grid

# One resample to the final timeline size
pxgrid normalize frames/ --out out/ --width 1920 --height 1080

# Try the coarse look, and find out whether it costs you the accent
pxgrid normalize frames/ --mode grid --base 480 --quantize 64 --strict
```

`--strict` exits non-zero when a saturated accent disappears, so a broken
normalisation cannot quietly ship.

## Python API

```python
from pxgrid import audit_path, snap_grid, to_size, quantize, load, save

a = audit_path("frame.png")
if not a.on_grid:
    print("smooth art:", a.recommendation)

img = load("frame.png")
out = to_size(img, (1920, 1080))          # single Lanczos resample
# out = snap_grid(img, base_width=480)    # coarse grid: BOX down, NEAREST up

reduced, guard = quantize(out, colors=64)
if not guard.kept:
    raise SystemExit(f"accent lost: {guard}")

save(out, "out/frame_1080.png")
```

## How it works

`run_stats()` run-length-encodes colour equality along both axes, taking care to
seed a boundary at the start of every line so a flat row never merges into the
row above it. From that it reports:

- **modal pitch** — the most common colour-run length ≥ 2, i.e. how wide one
  apparent block is;
- **pitch share** — how much of the image actually sits on that pitch;
- **unit ratio** — the share of runs exactly one pixel long.

A real grid concentrates on one pitch. A pixel-styled illustration spreads
across 1, 2, 3, 4, 8 and everything between.

## Honest limits

- `chromatic_pixels()` is a **survival check**, not a prop detector. A sunset
  sky or a traffic-light-heavy street reads high, and a quantiser can even raise
  the count by pushing colours apart. Compare the same image before and after one
  step; don't use it to find objects.
- The verdict thresholds are calibrated on generative output. Hand-drawn pixel
  art with heavy dithering can land in `mixed` territory; check `--json` numbers
  before trusting the label.
- No palette extraction, dithering control, or APNG/GIF output yet.

## 中文速览

生成模型给的「像素风」图，多数其实是高分辨率插画：几万个颜色、抗锯齿描边、
满屏 1px 噪声。这类图直接用最近邻缩放会糊，用调色板量化会把小面积高饱和色
（比如贯穿全片的红本子）整块吃掉——实测 48 色和 64 色都让红色归零。

`pxgrid` 先量后缩：

```bash
pxgrid audit 帧目录/                       # 判定是真网格还是像素风插画
pxgrid normalize 帧目录/ --out 输出去/      # 单次重采样到 1080p
pxgrid normalize 帧目录/ --quantize 64 --strict   # 量化并检测道具是否丢失
```

判定标准：真网格的「众数色块宽度占比」在 0.9 以上，假网格只有 0.1–0.25，
两者不重叠。

## License

MIT. See [LICENSE](LICENSE).
