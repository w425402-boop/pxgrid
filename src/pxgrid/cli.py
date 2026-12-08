"""Command line entry point: ``pxgrid audit`` and ``pxgrid normalize``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .audit import as_array, audit_path, chromatic_pixels, load
from .normalize import FULL_HD, quantize, save, snap_grid, to_size

EXTS = {".png", ".jpg", ".jpeg", ".webp"}
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


def _images(targets: list[str]) -> list[Path]:
    """Expand files and directories into a sorted, de-duplicated image list."""
    found: list[Path] = []
    for raw in targets:
        p = Path(raw)
        if p.is_dir():
            found.extend(
                sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
            )
        elif p.is_file():
            found.append(p)
        else:
            print(f"pxgrid: not found: {raw}", file=sys.stderr)
            raise SystemExit(EXIT_USAGE)
    seen: set[Path] = set()
    unique: list[Path] = []
    for f in found:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(f)
    if not unique:
        print("pxgrid: no images matched", file=sys.stderr)
        raise SystemExit(EXIT_USAGE)
    return unique


def _cmd_audit(args: argparse.Namespace) -> int:
    files = _images(args.targets)
    failures = 0
    for f in files:
        try:
            a = audit_path(f, chroma_min=args.chroma_min, value_min=args.value_min)
        except OSError as exc:
            print(f"{f.name}: unreadable ({exc})", file=sys.stderr)
            failures += 1
            continue
        if args.json:
            print(a.to_json())
            continue
        print(
            f"{f.name:<44} {a.width}x{a.height:<5} "
            f"colors {a.colors:<7} pitch {a.pitch_x}/{a.pitch_y} "
            f"1px {a.unit_ratio:>6.1%} chroma {a.chromatic_pixels:<8} "
            f"{a.verdict}  [{a.recommendation}]"
        )
        if args.expect_grid and not a.on_grid:
            failures += 1
    if failures:
        print(f"pxgrid: {failures} image(s) failed the requested check", file=sys.stderr)
        return EXIT_FAILED
    return EXIT_OK


def _chroma_fraction(
    img: Image.Image, chroma_min: int, value_min: int
) -> tuple[int, float]:
    """Saturated pixel count plus its share of the frame.

    Counts are only comparable at equal size, so the CLI reports the share —
    a resample changes the pixel budget, and a raw count would look like a gain.
    """
    count = chromatic_pixels(as_array(img), chroma_min, value_min)
    total = img.size[0] * img.size[1]
    return count, (count / total if total else 0.0)


def _cmd_normalize(args: argparse.Namespace) -> int:
    files = _images(args.targets)
    out_dir = Path(args.out)
    size = (args.width, args.height)
    failures = 0

    for f in files:
        try:
            img = load(f)
        except OSError as exc:
            print(f"{f.name}: unreadable ({exc})", file=sys.stderr)
            failures += 1
            continue

        _, before_frac = _chroma_fraction(img, args.chroma_min, args.value_min)

        if args.mode == "grid":
            out = snap_grid(img, base_width=args.base, size=size)
        else:
            out = to_size(img, size=size, resample=args.resample)

        note = ""
        if args.quantize:
            reduced, before_q = _chroma_fraction(out, args.chroma_min, args.value_min)
            out, _ = quantize(
                out, colors=args.quantize, chroma_min=args.chroma_min,
                value_min=args.value_min,
            )
            _, after_q = _chroma_fraction(out, args.chroma_min, args.value_min)
            note = f" quantize {args.quantize}: {before_q:.3%} -> {after_q:.3%}"
            if before_q > 0 and after_q == 0:
                note += "  ACCENT LOST"
                failures += 1

        after_count, after_frac = _chroma_fraction(out, args.chroma_min, args.value_min)
        if not args.quantize and args.strict and before_frac > 0 and after_frac == 0:
            note += "  ACCENT LOST"
            failures += 1

        dst = save(out, out_dir / f"{f.stem}{args.suffix}.png")
        print(
            f"{f.name:<44} -> {dst.name:<30} "
            f"chroma {before_frac:.3%} -> {after_frac:.3%} ({after_count} px){note}"
        )

    print(f"\n{len(files)} file(s) -> {out_dir.resolve()}")
    return EXIT_FAILED if failures else EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pxgrid",
        description="Audit and normalize AI-generated pixel-art frames.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="measure colour count, pixel pitch and grid verdict")
    a.add_argument("targets", nargs="+", help="image files and/or directories")
    a.add_argument("--json", action="store_true", help="one JSON object per image")
    a.add_argument("--expect-grid", action="store_true",
                   help="exit 1 unless every image is a true pixel grid")
    a.add_argument("--chroma-min", type=int, default=60, dest="chroma_min")
    a.add_argument("--value-min", type=int, default=90, dest="value_min")
    a.set_defaults(func=_cmd_audit)

    n = sub.add_parser("normalize", help="resample to a final video size in one pass")
    n.add_argument("targets", nargs="+", help="image files and/or directories")
    n.add_argument("--out", default="./_pxgrid", help="output directory")
    n.add_argument("--width", type=int, default=FULL_HD[0])
    n.add_argument("--height", type=int, default=FULL_HD[1])
    n.add_argument("--mode", choices=("lanczos", "grid"), default="lanczos",
                   help="lanczos: single high-quality resample; "
                        "grid: snap to a coarse pixel grid then integer-upscale")
    n.add_argument("--resample", default="lanczos",
                   help="resampler for --mode lanczos")
    n.add_argument("--base", type=int, default=480,
                   help="base width for --mode grid")
    n.add_argument("--quantize", type=int, default=0,
                   help="palette size (0 = off); reports accent survival")
    n.add_argument("--suffix", default="_px", help="output filename suffix")
    n.add_argument("--strict", action="store_true",
                   help="exit 1 if a saturated accent disappears")
    n.add_argument("--chroma-min", type=int, default=60, dest="chroma_min")
    n.add_argument("--value-min", type=int, default=90, dest="value_min")
    n.set_defaults(func=_cmd_normalize)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
