"""Convert all 2x upscaled GTA IV PNG textures into D3D9-compatible DDS files.

Purpose:
    Read upscaled 2x PNGs from all eight Kaggle shard output folders (or a
    merged upscaled directory) alongside extracted-textures/manifest.csv, convert
    each texture to its GTA-IV-compatible DDS format (DXT1, DXT3, DXT5, BGRA,
    or L8, never BC7) with engine-native mipmap chains (orig_mip_levels + 1
    when orig_mip_levels > 1, else 1), and validate every DDS header.

Inputs:
    --extracted-manifest  Path to extracted-textures/manifest.csv.
    --upscaled-dir        Optional merged upscaled-textures directory.
    --notebooks-dir       Directory containing shard output folders (default: notebooks/).
    --texconv             Path to DirectXTex texconv.exe.
    --out                 Output directory (default: dds-textures/).
    --workers             Parallel texconv worker count (default: 12).
    --force               Reconvert existing DDS files instead of resuming.

Outputs:
    <out>/assets/<container_vpath>/<texture_name>.dds
    <out>/manifest.csv
    <out>/summary.json
    .agent-local/logs/convert_to_dds.log

Run:
    .venv/Scripts/python scripts/convert_to_dds.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rage_gta4 as rg

PIXEL_FORMAT_TO_TEXCONV = {
    "BC1": "DXT1",
    "BC2": "DXT3",
    "BC3": "DXT5",
    "BGRA": "B8G8R8A8_UNORM",
    "B8G8R8A8": "B8G8R8A8_UNORM",
    "L8": "R8_UNORM",
}


@dataclass(frozen=True)
class ConvertTask:
    """One upscaled PNG texture scheduled for DDS conversion."""

    source_kind: str
    container_vpath: str
    texture_name: str
    orig_width: int
    orig_height: int
    orig_format: str
    orig_mips: int
    target_mips: int
    tc_format: str
    src_png: Path
    dst_dds: Path
    dds_relpath: str


def default_texconv_path(repo_root: Path) -> Path:
    """Locate texconv.exe inside repo-local tools or PATH."""
    local = repo_root / ".agent-local" / "tools" / "directxtex" / "texconv.exe"
    if local.is_file():
        return local
    found = shutil.which("texconv.exe") or shutil.which("texconv")
    return Path(found) if found else local


def discover_upscaled_pngs(
    repo_root: Path, upscaled_dir: Path | None, notebooks_dir: Path
) -> dict[str, Path]:
    """Build output_relpath -> upscaled PNG Path index from merged or shard dirs."""
    index: dict[str, Path] = {}
    if upscaled_dir is not None and (upscaled_dir / "assets").is_dir():
        for csv_path in sorted(upscaled_dir.glob("manifest*.csv")):
            with csv_path.open("r", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    rel = row["output_relpath"]
                    p = upscaled_dir / rel
                    if p.is_file():
                        index[rel] = p
        if not index:
            for p in (upscaled_dir / "assets").rglob("*.png"):
                rel = p.relative_to(upscaled_dir).as_posix()
                index[rel] = p
        if index:
            return index

    for shard_dir in sorted(notebooks_dir.glob("gta4-upscale-*-shard*")):
        up_dir = shard_dir / "upscaled-textures"
        if not up_dir.is_dir():
            continue
        csvs = sorted(up_dir.glob("manifest_shard_*.csv"))
        if csvs:
            for csv_path in csvs:
                with csv_path.open("r", newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        rel = row["output_relpath"]
                        p = up_dir / rel
                        if p.is_file():
                            index[rel] = p
        elif (up_dir / "assets").is_dir():
            for p in (up_dir / "assets").rglob("*.png"):
                rel = p.relative_to(up_dir).as_posix()
                index[rel] = p
    return index


def build_tasks(
    manifest_path: Path,
    png_index: dict[str, Path],
    out_dir: Path,
    force: bool,
) -> tuple[list[ConvertTask], list[ConvertTask], list[str]]:
    """Load manifest rows and separate into pending conversion vs already valid."""
    pending: list[ConvertTask] = []
    all_tasks: list[ConvertTask] = []
    missing: list[str] = []

    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rel = row["output_relpath"]
            src_png = png_index.get(rel)
            if src_png is None:
                missing.append(rel)
                continue
            orig_w = int(row["width"])
            orig_h = int(row["height"])
            orig_fmt = row["pixel_format"]
            orig_mips = int(row["mip_levels"])
            tc_fmt = PIXEL_FORMAT_TO_TEXCONV.get(orig_fmt)
            if tc_fmt is None:
                missing.append(f"{rel} (unsupported format {orig_fmt})")
                continue
            target_mips = orig_mips + 1 if orig_mips > 1 else 1
            dds_rel = str(Path(rel).with_suffix(".dds").as_posix())
            dst_dds = out_dir / dds_rel
            task = ConvertTask(
                source_kind=row["source_kind"],
                container_vpath=row["container_vpath"],
                texture_name=row["texture_name"],
                orig_width=orig_w,
                orig_height=orig_h,
                orig_format=orig_fmt,
                orig_mips=orig_mips,
                target_mips=target_mips,
                tc_format=tc_fmt,
                src_png=src_png,
                dst_dds=dst_dds,
                dds_relpath=dds_rel,
            )
            all_tasks.append(task)
            if not force and dst_dds.is_file() and dst_dds.stat().st_size > 128:
                try:
                    parsed = rg.parse_dds(dst_dds.read_bytes(), task.texture_name)
                    if (
                        parsed.width == orig_w * 2
                        and parsed.height == orig_h * 2
                        and parsed.levels == target_mips
                    ):
                        continue
                except (OSError, ValueError):
                    pass
            pending.append(task)
    return all_tasks, pending, missing


def create_unique_stem_batches(
    tasks: list[ConvertTask], max_batch: int = 256
) -> list[tuple[str, int, list[ConvertTask]]]:
    """Group tasks by (tc_format, target_mips) with unique lowercased filename stems."""
    grouped: dict[tuple[str, int], list[ConvertTask]] = {}
    for task in tasks:
        grouped.setdefault((task.tc_format, task.target_mips), []).append(task)

    batches: list[tuple[str, int, list[ConvertTask]]] = []
    for (tc_fmt, mips), items in grouped.items():
        cur_batch: list[ConvertTask] = []
        seen_stems: set[str] = set()
        for item in items:
            stem = item.src_png.stem.lower()
            if stem in seen_stems or len(cur_batch) >= max_batch:
                batches.append((tc_fmt, mips, cur_batch))
                cur_batch = []
                seen_stems = set()
            cur_batch.append(item)
            seen_stems.add(stem)
        if cur_batch:
            batches.append((tc_fmt, mips, cur_batch))
    return batches


def run_batch(
    batch_id: int,
    tc_fmt: str,
    target_mips: int,
    items: list[ConvertTask],
    texconv_exe: Path,
    stage_root: Path,
) -> tuple[int, list[str]]:
    """Run texconv.exe on one collision-free batch and validate output DDS files."""
    stage_dir = stage_root / f"batch_{batch_id}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    flist = stage_dir / "flist.txt"
    flist.write_text("\n".join(str(t.src_png) for t in items), encoding="utf-8")

    cmd = [
        str(texconv_exe),
        "-nologo",
        "-y",
        "-dx9",
        "--ignore-srgb",
        "-sepalpha",
        "-m",
        str(target_mips),
        "-f",
        tc_fmt,
        "--single-proc",
        "-flist",
        str(flist),
        "-o",
        str(stage_dir),
    ]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    errors: list[str] = []
    if res.returncode != 0:
        errors.append(
            f"texconv batch {batch_id} ({tc_fmt} m={target_mips}) exited {res.returncode}: "
            f"{(res.stderr or res.stdout).strip()[:400]}"
        )
        shutil.rmtree(stage_dir, ignore_errors=True)
        return 0, errors

    converted = 0
    for task in items:
        staged_dds = stage_dir / f"{task.src_png.stem}.dds"
        if not staged_dds.is_file():
            errors.append(f"Missing DDS output for {task.dds_relpath}.")
            continue
        try:
            dds_bytes = staged_dds.read_bytes()
            parsed = rg.parse_dds(dds_bytes, task.texture_name)
            if (
                parsed.width != task.orig_width * 2
                or parsed.height != task.orig_height * 2
                or parsed.levels != task.target_mips
            ):
                errors.append(
                    f"Dimension/mip mismatch on {task.dds_relpath}: got "
                    f"{parsed.width}x{parsed.height} m={parsed.levels}, expected "
                    f"{task.orig_width * 2}x{task.orig_height * 2} m={task.target_mips}."
                )
                continue
        except (OSError, ValueError) as exc:
            errors.append(f"Invalid DDS {task.dds_relpath}: {exc}")
            continue
        task.dst_dds.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged_dds), str(task.dst_dds))
        converted += 1

    shutil.rmtree(stage_dir, ignore_errors=True)
    return converted, errors


def parse_args(repo_root: Path) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Convert 2x upscaled GTA IV PNGs into validated D3D9 DDS files."
    )
    parser.add_argument(
        "--extracted-manifest",
        default=str(repo_root / "extracted-textures" / "manifest.csv"),
        help="Path to extracted-textures/manifest.csv.",
    )
    parser.add_argument(
        "--upscaled-dir",
        default=str(repo_root / "upscaled-textures"),
        help="Merged upscaled-textures folder (falls back to notebooks/ shard outputs).",
    )
    parser.add_argument(
        "--notebooks-dir",
        default=str(repo_root / "notebooks"),
        help="Directory containing downloaded gta4-upscale-*-shard* folders.",
    )
    parser.add_argument(
        "--texconv",
        default=str(default_texconv_path(repo_root)),
        help="Path to DirectXTex texconv.exe.",
    )
    parser.add_argument(
        "--out",
        default=str(repo_root / "dds-textures"),
        help="Output DDS dataset directory.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(12, os.cpu_count() or 8),
        help="Number of parallel texconv worker processes.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reconvert all textures even if valid DDS outputs already exist.",
    )
    return parser.parse_args()


def main() -> int:
    """Run parallel PNG-to-DDS conversion, validation, and manifest generation."""
    repo_root = Path(__file__).resolve().parent.parent
    args = parse_args(repo_root)

    manifest_path = Path(args.extracted_manifest).resolve()
    upscaled_dir = Path(args.upscaled_dir).resolve()
    notebooks_dir = Path(args.notebooks_dir).resolve()
    texconv_exe = Path(args.texconv).resolve()
    out_dir = Path(args.out).resolve()
    stage_root = repo_root / ".agent-local" / "tmp" / "dds_stage"
    log_dir = repo_root / ".agent-local" / "logs"

    if not manifest_path.is_file():
        print(f"Error: Extracted manifest not found: {manifest_path}.", file=sys.stderr)
        return 1
    if not texconv_exe.is_file():
        print(f"Error: texconv.exe not found: {texconv_exe}.", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("Indexing upscaled PNG files from shards or merged directory.")
    png_index = discover_upscaled_pngs(repo_root, upscaled_dir, notebooks_dir)
    print(f"Indexed {len(png_index)} upscaled PNGs in {time.time() - t0:.1f}s.")

    all_tasks, pending, missing = build_tasks(
        manifest_path, png_index, out_dir, args.force
    )
    if missing:
        print(
            f"Warning: {len(missing)} manifest entries missing upscaled PNGs (first: {missing[0]}).",
            file=sys.stderr,
        )

    skipped = len(all_tasks) - len(pending)
    print(
        f"Total valid manifest entries: {len(all_tasks)}. "
        f"Already converted: {skipped}. Pending conversion: {len(pending)}."
    )

    batches = create_unique_stem_batches(pending, max_batch=256)
    converted_total = 0
    errors: list[str] = []
    if batches:
        t_conv = time.time()
        next_log = 5000
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    run_batch,
                    idx,
                    tc_fmt,
                    mips,
                    items,
                    texconv_exe,
                    stage_root,
                )
                for idx, (tc_fmt, mips, items) in enumerate(batches)
            ]
            for fut in as_completed(futs):
                cnt, errs = fut.result()
                converted_total += cnt
                errors.extend(errs)
                if converted_total >= next_log or converted_total == len(pending):
                    elapsed = max(0.01, time.time() - t_conv)
                    rate = converted_total / elapsed
                    eta_s = (len(pending) - converted_total) / max(rate, 0.1)
                    print(
                        f"DDS progress: {converted_total}/{len(pending)} "
                        f"({rate:.1f} tex/s, ETA {eta_s / 60.0:.1f} min, errors={len(errors)})."
                    )
                    while next_log <= converted_total:
                        next_log += 5000

    shutil.rmtree(stage_root, ignore_errors=True)

    # Write DDS manifest and summary
    dds_manifest_path = out_dir / "manifest.csv"
    total_dds_bytes = 0
    by_format: dict[str, int] = {}
    with dds_manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "source_kind",
                "container_vpath",
                "texture_name",
                "width",
                "height",
                "pixel_format",
                "mip_levels",
                "dds_bytes",
                "dds_relpath",
            ]
        )
        for task in all_tasks:
            sz = task.dst_dds.stat().st_size if task.dst_dds.is_file() else 0
            total_dds_bytes += sz
            by_format[task.orig_format] = by_format.get(task.orig_format, 0) + 1
            writer.writerow(
                [
                    task.source_kind,
                    task.container_vpath,
                    task.texture_name,
                    task.orig_width * 2,
                    task.orig_height * 2,
                    task.orig_format,
                    task.target_mips,
                    sz,
                    task.dds_relpath,
                ]
            )

    elapsed_total = round(time.time() - t0, 2)
    summary = {
        "total_manifest_entries": len(all_tasks),
        "missing_upscaled_pngs": len(missing),
        "already_converted_skipped": skipped,
        "newly_converted": converted_total,
        "error_count": len(errors),
        "total_dds_bytes": total_dds_bytes,
        "total_dds_gb": round(total_dds_bytes / 1e9, 3),
        "textures_by_pixel_format": by_format,
        "elapsed_seconds": elapsed_total,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    log_lines = [json.dumps(summary, indent=2)]
    if errors:
        log_lines.append("\nErrors:")
        log_lines.extend(f"  {e}" for e in errors[:200])
    (log_dir / "convert_to_dds.log").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )

    print(
        f"DDS conversion finished in {elapsed_total}s. "
        f"Total DDS: {len(all_tasks)} ({summary['total_dds_gb']} GB), errors: {len(errors)}."
    )
    return 0 if not errors and not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
