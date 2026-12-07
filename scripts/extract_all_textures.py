"""Extract all GTA IV .wtd and embedded .wdr textures to PNG with a metadata manifest.

Purpose:
    Enumerate every .img/.rpf archive and loose .wtd file in a Grand Theft Auto IV
    installation, extract all textures as PNG files using OpenRAGE, and write a
    complete metadata manifest (dimensions, pixel format, mip levels) for later
    DDS conversion and re-injection.

Inputs:
    --game       Path to the Grand Theft Auto IV root directory (or GTA4_GAME_DIR).
    --openrage   Path to openrage.exe (defaults to repo-local .agent-local tool).
    --out        Output directory (defaults to <repo>/extracted-textures).
    --workers    Number of parallel worker threads (default: 16).
    --limit      Optional limit on containers processed, for testing.

Outputs:
    <out>/assets/<container_vpath>/<texture_name>.png
    <out>/manifest.csv
    <out>/summary.json
    <out>/errors.csv

Run:
    python scripts/extract_all_textures.py --game "D:\\Games\\Grand Theft Auto IV"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

TEXTURE_LINE_RE = re.compile(
    r"^(.+?)\s+(\d+)x(\d+)\s+(\S+)\s+mips\s+(\d+)\s+(\S+)\s+(.+)$"
)
UNSAFE_NAME_RE = re.compile(rb"memory:\$[0-9a-fA-F]+,\d+,\d+:([^\x00]+)\x00")
ARCHIVE_SUFFIXES = {".img", ".rpf"}
CONTAINER_SUFFIXES = {".wtd", ".wdr"}


@dataclass
class TextureRecord:
    """Metadata for one extracted texture image."""

    source_kind: str
    container_vpath: str
    texture_name: str
    width: int
    height: int
    pixel_format: str
    mip_levels: int
    output_relpath: str


def default_openrage_path(repo_root: Path) -> Path:
    """Locate openrage.exe inside the repo-local tools folder."""
    candidates = sorted(
        (repo_root / ".agent-local" / "tools" / "openrage").rglob("openrage.exe")
    )
    if candidates:
        return candidates[0]
    return (
        repo_root
        / ".agent-local"
        / "tools"
        / "openrage"
        / "openrage-v0.8.0-windows-x86_64"
        / "openrage.exe"
    )


def parse_dds_header(dds_path: Path) -> tuple[int, int, str, int]:
    """Read width, height, pixel format, and mip count from a DDS file header."""
    data = dds_path.read_bytes()
    if len(data) < 128 or data[:4] != b"DDS ":
        return (0, 0, "UNKNOWN", 1)
    height = struct.unpack_from("<I", data, 12)[0]
    width = struct.unpack_from("<I", data, 16)[0]
    mips = struct.unpack_from("<I", data, 28)[0] or 1
    pf_flags = struct.unpack_from("<I", data, 80)[0]
    fourcc = data[84:88]
    rgb_bits = struct.unpack_from("<I", data, 88)[0]

    if pf_flags & 0x4:
        code = fourcc.decode("ascii", errors="replace").strip("\x00")
        mapping = {"DXT1": "BC1", "DXT3": "BC2", "DXT5": "BC3"}
        pixel_format = mapping.get(code, code)
    elif rgb_bits == 32:
        pixel_format = "BGRA"
    elif rgb_bits == 8:
        pixel_format = "L8"
    else:
        pixel_format = f"RAW{rgb_bits}"
    return (width, height, pixel_format, mips)


def list_archive_containers(
    openrage_exe: Path, game_dir: Path, archive_vpath: str
) -> tuple[str, list[str], str | None]:
    """List .wtd and .wdr entries inside one archive using openrage ls -r."""
    res = subprocess.run(
        [
            str(openrage_exe),
            "--game",
            str(game_dir),
            "--json",
            "ls",
            "-r",
            archive_vpath,
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return (archive_vpath, [], res.stderr.strip() or "ls failed")
    try:
        items = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        return (archive_vpath, [], f"Invalid JSON from ls: {exc}")

    containers = []
    for item in items:
        if item.get("folder"):
            continue
        inner_path = item["path"].replace("\\", "/")
        if Path(inner_path).suffix.lower() in CONTAINER_SUFFIXES:
            containers.append(f"{archive_vpath}/{inner_path}")
    return (archive_vpath, containers, None)


def sanitize_rsc5_wtd(wtd_bytes: bytes) -> bytes | None:
    """Strip memory:$addr,size,idx: prefixes from RSC5 .wtd texture names."""
    if len(wtd_bytes) < 12 or wtd_bytes[:4] != b"RSC\x05":
        return None
    try:
        raw = zlib.decompress(wtd_bytes[12:])
    except zlib.error:
        return None
    sanitized = UNSAFE_NAME_RE.sub(
        lambda m: m.group(1) + b"\x00" * (len(m.group(0)) - len(m.group(1))), raw
    )
    if sanitized == raw:
        return None
    return wtd_bytes[:12] + zlib.compress(sanitized)


def export_wtd_via_stage(
    openrage_exe: Path,
    game_dir: Path,
    assets_dir: Path,
    stage_dir: Path,
    target_vpath_or_file: str,
    container_vpath: str,
    source_kind: str,
) -> tuple[list[TextureRecord], list[str], str | None]:
    """Export one .wtd via extract --as png and --as dds into assets_dir."""
    png_stage = stage_dir / "png"
    dds_stage = stage_dir / "dds"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    png_stage.mkdir(parents=True, exist_ok=True)
    dds_stage.mkdir(parents=True, exist_ok=True)

    res_png = subprocess.run(
        [
            str(openrage_exe),
            "--game",
            str(game_dir),
            "extract",
            target_vpath_or_file,
            "-o",
            str(png_stage),
            "--as",
            "png",
        ],
        capture_output=True,
        text=True,
    )
    if res_png.returncode != 0:
        err_text = (res_png.stderr or res_png.stdout).strip()
        return ([], [], err_text or "Extract --as png failed")

    res_dds = subprocess.run(
        [
            str(openrage_exe),
            "--game",
            str(game_dir),
            "extract",
            target_vpath_or_file,
            "-o",
            str(dds_stage),
            "--as",
            "dds",
        ],
        capture_output=True,
        text=True,
    )

    out_dir = assets_dir / container_vpath
    out_dir.mkdir(parents=True, exist_ok=True)

    png_files = sorted(png_stage.rglob("*.png"))
    dds_by_stem = (
        {p.stem.lower(): p for p in dds_stage.rglob("*.dds")}
        if res_dds.returncode == 0
        else {}
    )

    records: list[TextureRecord] = []
    for png_file in png_files:
        target_png = out_dir / png_file.name
        shutil.move(str(png_file), str(target_png))
        dds_file = dds_by_stem.get(png_file.stem.lower())
        width, height, pixel_format, mips = (
            parse_dds_header(dds_file) if dds_file else (0, 0, "UNKNOWN", 1)
        )
        rel = target_png.relative_to(assets_dir.parent).as_posix()
        records.append(
            TextureRecord(
                source_kind=source_kind,
                container_vpath=container_vpath,
                texture_name=png_file.stem,
                width=width,
                height=height,
                pixel_format=pixel_format,
                mip_levels=mips,
                output_relpath=rel,
            )
        )

    if not records and not any(out_dir.iterdir()):
        remove_empty_parents(out_dir, assets_dir)
    return (records, [], None)


def export_archived_container(
    openrage_exe: Path,
    game_dir: Path,
    assets_dir: Path,
    tmp_root: Path,
    container_vpath: str,
    worker_idx: int,
) -> tuple[list[TextureRecord], list[str], str | None]:
    """Export all textures from one archived .wtd or .wdr container to PNG."""
    out_dir = assets_dir / container_vpath
    out_dir.mkdir(parents=True, exist_ok=True)

    res = subprocess.run(
        [
            str(openrage_exe),
            "--game",
            str(game_dir),
            "textures",
            container_vpath,
            "--export",
            str(out_dir),
            "--png",
        ],
        capture_output=True,
        text=True,
    )

    source_kind = f"archived_{Path(container_vpath).suffix.lower().lstrip('.')}"
    combined = f"{res.stdout}\n{res.stderr}"

    if "unsafe texture name" in combined or "unsafe name" in combined:
        if container_vpath.lower().endswith(".wtd"):
            stage_dir = tmp_root / f"arch_san_{worker_idx}"
            raw_stage = stage_dir / "raw"
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
            raw_stage.mkdir(parents=True, exist_ok=True)
            ext_res = subprocess.run(
                [
                    str(openrage_exe),
                    "--game",
                    str(game_dir),
                    "extract",
                    container_vpath,
                    "-o",
                    str(raw_stage),
                ],
                capture_output=True,
                text=True,
            )
            raw_files = (
                list(raw_stage.rglob("*.wtd")) if ext_res.returncode == 0 else []
            )
            if raw_files:
                sanitized = sanitize_rsc5_wtd(raw_files[0].read_bytes())
                if sanitized is not None:
                    san_path = stage_dir / Path(container_vpath).name
                    san_path.write_bytes(sanitized)
                    recs, warns, err = export_wtd_via_stage(
                        openrage_exe,
                        game_dir,
                        assets_dir,
                        stage_dir / "work",
                        str(san_path),
                        container_vpath,
                        source_kind,
                    )
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    if not err:
                        return (recs, warns, None)
            shutil.rmtree(stage_dir, ignore_errors=True)

    if res.returncode != 0:
        err_text = (res.stderr or res.stdout).strip()
        if not any(out_dir.iterdir()):
            remove_empty_parents(out_dir, assets_dir)
        if "has no textures of its own" in err_text:
            return ([], [], None)
        return ([], [], err_text or f"Exit code {res.returncode}")

    records: list[TextureRecord] = []
    warnings: list[str] = []

    for line in res.stdout.splitlines():
        match = TEXTURE_LINE_RE.match(line.strip())
        if not match:
            continue
        tex_name = match.group(1).strip()
        width = int(match.group(2))
        height = int(match.group(3))
        pixel_format = match.group(4)
        mip_levels = int(match.group(5))
        png_path = out_dir / f"{tex_name}.png"
        if not png_path.exists():
            warnings.append(
                f"Expected PNG missing after export: {container_vpath}/{tex_name}.png"
            )
            continue
        rel = png_path.relative_to(assets_dir.parent).as_posix()
        records.append(
            TextureRecord(
                source_kind=source_kind,
                container_vpath=container_vpath,
                texture_name=tex_name,
                width=width,
                height=height,
                pixel_format=pixel_format,
                mip_levels=mip_levels,
                output_relpath=rel,
            )
        )

    if res.stderr.strip():
        warnings.append(res.stderr.strip())

    if not records and not any(out_dir.iterdir()):
        remove_empty_parents(out_dir, assets_dir)

    return (records, warnings, None)


def export_loose_wtd(
    openrage_exe: Path,
    game_dir: Path,
    assets_dir: Path,
    tmp_root: Path,
    container_vpath: str,
    worker_idx: int,
) -> tuple[list[TextureRecord], list[str], str | None]:
    """Export one loose .wtd file, sanitizing unsafe memory:$ prefixes if needed."""
    stage_dir = tmp_root / f"loose_{worker_idx}"
    recs, warns, err = export_wtd_via_stage(
        openrage_exe,
        game_dir,
        assets_dir,
        stage_dir,
        container_vpath,
        container_vpath,
        "loose_wtd",
    )
    if err and "unsafe name" in err:
        raw_path = game_dir / container_vpath
        sanitized = (
            sanitize_rsc5_wtd(raw_path.read_bytes()) if raw_path.is_file() else None
        )
        if sanitized is not None:
            san_stage = tmp_root / f"loose_san_{worker_idx}"
            san_stage.mkdir(parents=True, exist_ok=True)
            san_file = san_stage / Path(container_vpath).name
            san_file.write_bytes(sanitized)
            recs, warns, err = export_wtd_via_stage(
                openrage_exe,
                game_dir,
                assets_dir,
                san_stage / "work",
                str(san_file),
                container_vpath,
                "loose_wtd",
            )
            shutil.rmtree(san_stage, ignore_errors=True)
    shutil.rmtree(stage_dir, ignore_errors=True)
    return (recs, warns, err)


def remove_empty_parents(path: Path, stop_at: Path) -> None:
    """Remove empty directories up to stop_at without deleting stop_at."""
    current = path
    while current != stop_at and current.exists():
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def parse_args(repo_root: Path) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Extract all GTA IV .wtd and .wdr textures to PNG with manifest."
    )
    parser.add_argument(
        "--game",
        default=os.environ.get("GTA4_GAME_DIR", ""),
        help="Path to the Grand Theft Auto IV directory (or set GTA4_GAME_DIR).",
    )
    parser.add_argument(
        "--openrage",
        default=str(default_openrage_path(repo_root)),
        help="Path to openrage.exe.",
    )
    parser.add_argument(
        "--out",
        default=str(repo_root / "extracted-textures"),
        help="Destination folder for extracted PNGs and manifest.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of parallel worker threads.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of containers to process (0 means all).",
    )
    parser.add_argument(
        "--containers",
        nargs="+",
        default=[],
        help="Optional specific container virtual paths to re-extract and merge.",
    )
    return parser.parse_args()


def load_existing_manifest(manifest_path: Path) -> list[TextureRecord]:
    """Load existing TextureRecord rows from manifest.csv."""
    if not manifest_path.is_file():
        return []
    records: list[TextureRecord] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            records.append(
                TextureRecord(
                    source_kind=row["source_kind"],
                    container_vpath=row["container_vpath"],
                    texture_name=row["texture_name"],
                    width=int(row["width"]),
                    height=int(row["height"]),
                    pixel_format=row["pixel_format"],
                    mip_levels=int(row["mip_levels"]),
                    output_relpath=row["output_relpath"],
                )
            )
    return records


def main() -> int:
    """Run full texture discovery, PNG extraction, and manifest generation."""
    repo_root = Path(__file__).resolve().parent.parent
    args = parse_args(repo_root)

    if not args.game:
        print("Error: Specify --game or set GTA4_GAME_DIR.", file=sys.stderr)
        return 1

    game_dir = Path(args.game).resolve()
    openrage_exe = Path(args.openrage).resolve()
    out_dir = Path(args.out).resolve()
    assets_dir = out_dir / "assets"
    tmp_root = repo_root / ".agent-local" / "tmp" / "extract_stage"
    log_dir = repo_root / ".agent-local" / "logs"

    if not game_dir.is_dir():
        print(f"Error: Game directory not found: {game_dir}.", file=sys.stderr)
        return 1
    if not openrage_exe.is_file():
        print(f"Error: openrage.exe not found: {openrage_exe}.", file=sys.stderr)
        return 1

    assets_dir.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    print("Ensuring OpenRAGE archive keys are initialized.")
    key_res = subprocess.run(
        [str(openrage_exe), "--game", str(game_dir), "keys"],
        capture_output=True,
        text=True,
    )
    if key_res.returncode != 0:
        print(f"Error initializing keys: {key_res.stderr.strip()}.", file=sys.stderr)
        return 1

    errors: list[tuple[str, str]] = []
    warnings: list[tuple[str, str]] = []
    merge_mode = bool(args.containers)

    if merge_mode:
        loose_set = {
            p.relative_to(game_dir).as_posix()
            for p in game_dir.rglob("*.wtd")
            if p.is_file()
        }
        archived_containers = [c for c in args.containers if c not in loose_set]
        loose_wtds = [c for c in args.containers if c in loose_set]
        archives_count = 0
        loose_count = len(loose_wtds)
        wtd_count = sum(1 for c in archived_containers if c.lower().endswith(".wtd"))
        wdr_count = sum(1 for c in archived_containers if c.lower().endswith(".wdr"))
    else:
        archives = sorted(
            p.relative_to(game_dir).as_posix()
            for p in game_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in ARCHIVE_SUFFIXES
        )
        loose_wtds = sorted(
            p.relative_to(game_dir).as_posix()
            for p in game_dir.rglob("*")
            if p.is_file() and p.suffix.lower() == ".wtd"
        )
        print(
            f"Discovered {len(archives)} archives and "
            f"{len(loose_wtds)} loose .wtd files."
        )

        archived_containers = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(list_archive_containers, openrage_exe, game_dir, arch)
                for arch in archives
            ]
            for fut in as_completed(futures):
                arch_vpath, containers, err = fut.result()
                if err:
                    errors.append((arch_vpath, err))
                else:
                    archived_containers.extend(containers)

        archived_containers.sort()
        archives_count = len(archives)
        loose_count = len(loose_wtds)
        wtd_count = sum(1 for c in archived_containers if c.lower().endswith(".wtd"))
        wdr_count = sum(1 for c in archived_containers if c.lower().endswith(".wdr"))
        print(
            f"Found {len(archived_containers)} archived containers "
            f"({wtd_count} .wtd, {wdr_count} .wdr)."
        )

        if args.limit > 0:
            archived_containers = archived_containers[: args.limit]
            loose_wtds = loose_wtds[: max(0, min(len(loose_wtds), args.limit))]
            print(
                f"Applying test limit: {len(archived_containers)} archived, "
                f"{len(loose_wtds)} loose."
            )

    new_records: list[TextureRecord] = []
    total_jobs = len(archived_containers) + len(loose_wtds)
    completed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        arch_futures = {
            pool.submit(
                export_archived_container,
                openrage_exe,
                game_dir,
                assets_dir,
                tmp_root,
                vp,
                idx,
            ): vp
            for idx, vp in enumerate(archived_containers)
        }
        loose_futures = {
            pool.submit(
                export_loose_wtd, openrage_exe, game_dir, assets_dir, tmp_root, vp, idx
            ): vp
            for idx, vp in enumerate(loose_wtds)
        }

        all_futs = {**arch_futures, **loose_futures}
        for fut in as_completed(all_futs):
            vp = all_futs[fut]
            completed += 1
            records, warns, err = fut.result()
            if err:
                errors.append((vp, err))
            if warns:
                for w in warns:
                    warnings.append((vp, w))
            if records:
                new_records.extend(records)
            if completed % 1000 == 0 or completed == total_jobs:
                elapsed = time.time() - t_start
                print(
                    f"Progress: {completed}/{total_jobs} containers, "
                    f"{len(new_records)} textures extracted ({elapsed:.1f}s)."
                )

    shutil.rmtree(tmp_root, ignore_errors=True)

    manifest_path = out_dir / "manifest.csv"
    if merge_mode:
        replaced = set(args.containers)
        existing = [
            r
            for r in load_existing_manifest(manifest_path)
            if r.container_vpath not in replaced
        ]
        all_records = existing + new_records
        prev_summary_path = out_dir / "summary.json"
        if prev_summary_path.is_file():
            prev = json.loads(prev_summary_path.read_text(encoding="utf-8"))
            archives_count = prev.get("archives_scanned", archives_count)
            loose_count = prev.get("loose_wtd_scanned", loose_count)
            wtd_count = prev.get("archived_wtd_scanned", wtd_count)
            wdr_count = prev.get("archived_wdr_scanned", wdr_count)
    else:
        all_records = new_records

    all_records.sort(key=lambda r: (r.container_vpath, r.texture_name.lower()))
    containers_with_textures = len({r.container_vpath for r in all_records})

    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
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
                "output_relpath",
            ]
        )
        for r in all_records:
            writer.writerow(
                [
                    r.source_kind,
                    r.container_vpath,
                    r.texture_name,
                    r.width,
                    r.height,
                    r.pixel_format,
                    r.mip_levels,
                    r.output_relpath,
                ]
            )

    errors_path = out_dir / "errors.csv"
    with errors_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["container_vpath", "message"])
        for vp, msg in sorted(errors):
            writer.writerow([vp, msg])

    by_kind: dict[str, int] = {}
    by_format: dict[str, int] = {}
    for r in all_records:
        by_kind[r.source_kind] = by_kind.get(r.source_kind, 0) + 1
        by_format[r.pixel_format] = by_format.get(r.pixel_format, 0) + 1

    elapsed_total = round(time.time() - t_start, 2)
    summary = {
        "game_dir": str(game_dir),
        "archives_scanned": archives_count,
        "loose_wtd_scanned": loose_count,
        "archived_wtd_scanned": wtd_count,
        "archived_wdr_scanned": wdr_count,
        "containers_with_textures": containers_with_textures,
        "total_textures_extracted": len(all_records),
        "textures_by_source_kind": by_kind,
        "textures_by_pixel_format": by_format,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "elapsed_seconds": elapsed_total,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    log_path = log_dir / "extract_all_textures.log"
    log_lines = [json.dumps(summary, indent=2)]
    if warnings:
        log_lines.append("\nWarnings:")
        log_lines.extend(f"  {vp}: {w}" for vp, w in warnings[:200])
    if errors:
        log_lines.append("\nErrors:")
        log_lines.extend(f"  {vp}: {e}" for vp, e in errors[:200])
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    print(
        f"Extraction finished in {elapsed_total}s. Total textures: {len(all_records)}."
    )
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
