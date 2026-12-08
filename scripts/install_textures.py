"""Install or uninstall 2x upscaled GTA IV DDS textures across all game editions.

Purpose:
    Seamlessly load validated D3D9 DDS textures from dds-textures/ into any
    Grand Theft Auto IV installation (Base 1.0.4.0/1.0.7.0/1.0.8.0, EFLC
    1.1.2.0/1.1.3.0, or The Complete Edition 1.2.0.x), using FusionFix's
    non-destructive update/ OverLoader when installed or safely backing up and
    patching archives directly otherwise, with 1-click uninstall support.

Inputs:
    --game       Path to the Grand Theft Auto IV directory (auto-detected if omitted).
    --dds        Path to dds-textures directory (default: <repo>/dds-textures).
    --mode       Installation mode: auto, update, or direct (default: auto).
    --workers    Number of parallel archive worker threads (default: 8).
    --uninstall  Restore backups and remove installed texture overrides.
    --gui        Launch the graphical installer window for non-technical users.
    --dry-run    Inspect game edition and planned targets without modifying files.

Outputs:
    Patched .img, .rpf, and loose .wtd files in <game>/update/ (or in-place with
    backups in <game>/.gta4-hd-textures-backup/), updated commandline.txt, and
    .agent-local/logs/install_textures.log.

Run:
    .venv/Scripts/python scripts/install_textures.py --game "D:\\Games\\Grand Theft Auto IV"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rage_gta4 as rg

BACKUP_DIR_NAME = ".gta4-hd-textures-backup"
STATE_FILE_NAME = "install_state.json"
REQUIRED_CMDLINE_FLAGS = ("-nomemrestrict", "-norestrictions")


@dataclass(frozen=True)
class TargetJob:
    """One archive (.img/.rpf) or loose .wtd file scheduled for texture patching."""

    vpath: str
    kind: str  # "img", "rpf", or "loose_wtd"
    src_path: Path
    dst_path: Path
    # container_vpath -> {lower_tex_name: dds_path}
    containers: dict[str, dict[str, Path]]


def _split_vpath(container_vpath: str) -> tuple[str, str, str]:
    """Return (kind, archive_or_file_vpath, inner_path) for one container_vpath."""
    low = container_vpath.lower()
    for ext, kind in ((".img/", "img"), (".rpf/", "rpf")):
        idx = low.find(ext)
        if idx != -1:
            split_at = idx + len(ext) - 1
            return kind, container_vpath[:split_at], container_vpath[split_at + 1 :]
    return "loose_wtd", container_vpath, ""


def discover_game_dirs() -> list[Path]:
    """Search Windows Registry and common folders for GTA IV installations."""
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        try:
            resolved = p.resolve()
        except OSError:
            return
        key = str(resolved).lower()
        if key in seen:
            return
        if (resolved / "GTAIV.exe").is_file() or (resolved / "EFLC.exe").is_file():
            seen.add(key)
            candidates.append(resolved)

    if os.name == "nt":
        try:
            import winreg

            reg_paths = [
                (
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SOFTWARE\WOW6432Node\Valve\Steam",
                    "InstallPath",
                ),
                (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                (
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SOFTWARE\WOW6432Node\Rockstar Games\Grand Theft Auto IV",
                    "InstallFolder",
                ),
                (
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SOFTWARE\WOW6432Node\Rockstar Games\Grand Theft Auto IV Complete Edition",
                    "InstallFolder",
                ),
            ]
            steam_roots: list[Path] = []
            for hive, subkey, val_name in reg_paths:
                try:
                    with winreg.OpenKey(hive, subkey) as k:
                        val, _ = winreg.QueryValueEx(k, val_name)
                        p = Path(str(val))
                        if "Steam" in subkey and p.is_dir():
                            steam_roots.append(p)
                        else:
                            _add(p)
                            _add(p / "GTAIV")
                except OSError:
                    continue

            for sroot in steam_roots:
                _add(sroot / "steamapps" / "common" / "Grand Theft Auto IV" / "GTAIV")
                _add(sroot / "steamapps" / "common" / "Grand Theft Auto IV")
                vdf = sroot / "steamapps" / "libraryfolders.vdf"
                if vdf.is_file():
                    text = vdf.read_text(encoding="utf-8", errors="ignore")
                    for match in re.finditer(r'"path"\s+"([^"]+)"', text):
                        lib = Path(match.group(1).replace("\\\\", "\\"))
                        _add(
                            lib
                            / "steamapps"
                            / "common"
                            / "Grand Theft Auto IV"
                            / "GTAIV"
                        )
                        _add(lib / "steamapps" / "common" / "Grand Theft Auto IV")
        except ImportError:
            pass

    for drive in ("C:", "D:", "E:", "F:", "G:"):
        for sub in (
            "Games/Grand Theft Auto IV",
            "Games/Grand Theft Auto IV/GTAIV",
            "Program Files (x86)/Steam/steamapps/common/Grand Theft Auto IV/GTAIV",
            "Program Files (x86)/Rockstar Games/Grand Theft Auto IV",
            "SteamLibrary/steamapps/common/Grand Theft Auto IV/GTAIV",
        ):
            _add(Path(f"{drive}/{sub}"))

    return candidates


def resolve_install_mode(info: rg.GameInstallInfo, requested_mode: str) -> str:
    """Determine 'update' (FusionFix OverLoader) vs 'direct' in-place mode."""
    if requested_mode in ("update", "direct"):
        return requested_mode
    if info.has_fusionfix and info.has_asi_loader:
        return "update"
    return "direct"


def load_dds_index(
    dds_dir: Path,
) -> dict[str, tuple[str, str, dict[str, Path]]]:
    """Return target_vpath -> (kind, inner_root_kind, {container_vpath: {tex_lower: dds_path}})."""
    manifest_path = dds_dir / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"DDS manifest not found: {manifest_path}.")

    grouped: dict[str, tuple[str, dict[str, dict[str, Path]]]] = {}
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            c_vpath = row["container_vpath"]
            t_name = row["texture_name"].lower()
            dds_path = dds_dir / row["dds_relpath"]
            if not dds_path.is_file():
                continue
            kind, target_vp, _inner = _split_vpath(c_vpath)
            if target_vp not in grouped:
                grouped[target_vp] = (kind, {})
            grouped[target_vp][1].setdefault(c_vpath, {})[t_name] = dds_path
    return {k: (v[0], k, v[1]) for k, v in grouped.items()}


def plan_jobs(
    game_dir: Path,
    dds_dir: Path,
    mode: str,
) -> list[TargetJob]:
    """Build cross-edition TargetJob list matching files present in game_dir."""
    grouped = load_dds_index(dds_dir)
    jobs: list[TargetJob] = []

    for target_vp, (kind, _key, containers) in sorted(grouped.items()):
        is_update_entry = target_vp.startswith("update/")
        if mode == "direct" and is_update_entry:
            continue

        if mode == "update" and not is_update_entry:
            update_override = game_dir / "update" / target_vp
            # If FusionFix already ships an override in update/, handle it via its update/ entry
            # (or fall back to patching the existing override in-place if update/ target isn't listed).
            if update_override.exists():
                if f"update/{target_vp}" in grouped:
                    continue
                src_path = update_override
                dst_path = update_override
            else:
                src_path = game_dir / target_vp
                dst_path = update_override
        else:
            src_path = game_dir / target_vp
            dst_path = game_dir / target_vp

        if not src_path.is_file():
            continue

        # If processing an update/ file that also has base textures, merge fallback DDS map
        merged_containers = {k: dict(v) for k, v in containers.items()}
        if is_update_entry:
            base_vp = target_vp.removeprefix("update/")
            if base_vp in grouped:
                for base_c, base_texs in grouped[base_vp][2].items():
                    upd_c = f"update/{base_c}"
                    target_map = merged_containers.setdefault(upd_c, {})
                    for tname, dpath in base_texs.items():
                        target_map.setdefault(tname, dpath)

        jobs.append(
            TargetJob(
                vpath=target_vp,
                kind=kind,
                src_path=src_path,
                dst_path=dst_path,
                containers=merged_containers,
            )
        )
    return jobs


def _backup_if_needed(
    game_dir: Path, backup_root: Path, target_path: Path, state: dict
) -> None:
    """Copy target_path to backup_root once if it existed prior to installation."""
    rel = target_path.relative_to(game_dir).as_posix()
    if rel in state["backed_up"] or rel in state["created"]:
        return
    if target_path.exists():
        b_path = backup_root / "files" / rel
        b_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target_path, b_path)
        state["backed_up"].append(rel)
    else:
        state["created"].append(rel)


def _execute_one_job(
    job: TargetJob, key: bytes | None
) -> tuple[str, int, int, str | None]:
    """Patch all matching textures inside one archive or loose WTD."""
    try:
        if job.kind == "loose_wtd":
            reps_paths = job.containers.get(job.vpath, {})
            if not reps_paths:
                return job.vpath, 0, 0, None
            reps = {
                tname: rg.parse_dds(p.read_bytes(), tname)
                for tname, p in reps_paths.items()
            }
            orig_bytes = job.src_path.read_bytes()
            new_bytes, tex_cnt = rg.replace_textures_in_wtd(orig_bytes, reps)
            if tex_cnt > 0:
                job.dst_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = job.dst_path.with_suffix(job.dst_path.suffix + ".tmp")
                tmp.write_bytes(new_bytes)
                os.replace(tmp, job.dst_path)
                return job.vpath, 1, tex_cnt, None
            return job.vpath, 0, 0, None

        if job.kind == "img":
            arc = rg.Img3Archive(job.src_path, key)
            c_cnt = 0
            t_cnt = 0
            for entry in arc.entries:
                c_vp = f"{job.vpath}/{entry.name}"
                reps_paths = job.containers.get(c_vp)
                if not reps_paths:
                    # Try case-insensitive container lookup
                    low_c = c_vp.lower()
                    for k_vp, k_map in job.containers.items():
                        if k_vp.lower() == low_c:
                            reps_paths = k_map
                            break
                if not reps_paths:
                    continue
                low_name = entry.name.lower()
                if not low_name.endswith((".wtd", ".wdr")):
                    continue
                reps = {
                    tname: rg.parse_dds(p.read_bytes(), tname)
                    for tname, p in reps_paths.items()
                }
                raw = arc.read_entry(entry)
                if low_name.endswith(".wtd"):
                    new_raw, replaced = rg.replace_textures_in_wtd(raw, reps)
                else:
                    new_raw, replaced = rg.replace_textures_in_wdr(raw, reps)
                if replaced > 0:
                    entry.replacement_data = new_raw
                    c_cnt += 1
                    t_cnt += replaced
            if c_cnt > 0:
                arc.write_compacted(job.dst_path)
            return job.vpath, c_cnt, t_cnt, None

        if job.kind == "rpf":
            rpf = rg.Rpf2Archive(job.src_path, key)
            c_cnt = 0
            t_cnt = 0
            low_map = {k.lower(): v for k, v in job.containers.items()}
            for rel, node in rpf.iter_files():
                c_vp_low = f"{job.vpath}/{rel}".lower()
                reps_paths = low_map.get(c_vp_low)
                if not reps_paths:
                    continue
                low_name = rel.lower()
                if not low_name.endswith((".wtd", ".wdr")):
                    continue
                reps = {
                    tname: rg.parse_dds(p.read_bytes(), tname)
                    for tname, p in reps_paths.items()
                }
                raw = rpf.read_file(node)
                if low_name.endswith(".wtd"):
                    new_raw, replaced = rg.replace_textures_in_wtd(raw, reps)
                else:
                    new_raw, replaced = rg.replace_textures_in_wdr(raw, reps)
                if replaced > 0:
                    rpf.set_file(node, new_raw)
                    c_cnt += 1
                    t_cnt += replaced
            if c_cnt > 0:
                rpf.write_compacted(job.dst_path)
            return job.vpath, c_cnt, t_cnt, None

        return job.vpath, 0, 0, f"Unknown job kind: {job.kind}"
    except (OSError, ValueError, RuntimeError) as exc:
        return job.vpath, 0, 0, str(exc)


def ensure_commandline_flags(
    game_dir: Path, backup_root: Path, state: dict
) -> list[str]:
    """Ensure commandline.txt includes -nomemrestrict and -norestrictions."""
    cmd_path = game_dir / "commandline.txt"
    existed = cmd_path.is_file()
    if existed and "commandline_original" not in state:
        b_cmd = backup_root / "commandline.txt.orig"
        b_cmd.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cmd_path, b_cmd)
        state["commandline_original"] = True
    elif not existed and "commandline_created" not in state:
        state["commandline_created"] = True

    existing_lines = (
        cmd_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if existed
        else []
    )
    tokens = {tok.strip().lower() for line in existing_lines for tok in line.split()}
    added: list[str] = []
    for flag in REQUIRED_CMDLINE_FLAGS:
        if flag not in tokens:
            existing_lines.append(flag)
            added.append(flag)
    if added or not existed:
        cmd_path.write_text("\n".join(existing_lines).strip() + "\n", encoding="utf-8")
    return added


def install_textures(
    game_dir: Path,
    dds_dir: Path,
    mode: str = "auto",
    workers: int = 8,
    dry_run: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Install upscaled DDS textures into game_dir and return a summary dict."""
    info = rg.detect_game_installation(game_dir)
    if info.exe_path is None:
        raise FileNotFoundError(
            f"Neither GTAIV.exe nor EFLC.exe was found in {game_dir}."
        )
    resolved_mode = resolve_install_mode(info, mode)
    jobs = plan_jobs(game_dir, dds_dir, resolved_mode)

    if dry_run:
        return {
            "edition": info.edition,
            "file_version": info.file_version,
            "is_laa": info.is_laa,
            "has_fusionfix": info.has_fusionfix,
            "mode": resolved_mode,
            "planned_targets": len(jobs),
            "planned_containers": sum(len(j.containers) for j in jobs),
            "planned_textures": sum(
                len(texs) for j in jobs for texs in j.containers.values()
            ),
        }

    backup_root = game_dir / BACKUP_DIR_NAME
    backup_root.mkdir(parents=True, exist_ok=True)
    state_path = backup_root / STATE_FILE_NAME
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "mode": resolved_mode,
            "edition": info.edition,
            "file_version": info.file_version,
            "backed_up": [],
            "created": [],
        }

    if progress_cb:
        progress_cb(0, len(jobs), "Reading archive key from game executable.")
    key = rg.find_gta4_key(info.exe_path)

    # Back up every destination file before any worker writes to it
    for idx, job in enumerate(jobs):
        _backup_if_needed(game_dir, backup_root, job.dst_path, state)
        if progress_cb and idx % 50 == 0:
            progress_cb(
                0,
                len(jobs),
                f"Preparing backups ({idx + 1}/{len(jobs)} targets).",
            )
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Note: if src_path == dst_path, read directly from backup_root/files/<rel>
    # so the source file is immutable while dst_path is written atomically.
    prepared_jobs: list[TargetJob] = []
    for job in jobs:
        if job.src_path.resolve() == job.dst_path.resolve():
            rel = job.dst_path.relative_to(game_dir).as_posix()
            b_src = backup_root / "files" / rel
            if b_src.is_file():
                prepared_jobs.append(
                    TargetJob(
                        vpath=job.vpath,
                        kind=job.kind,
                        src_path=b_src,
                        dst_path=job.dst_path,
                        containers=job.containers,
                    )
                )
                continue
        prepared_jobs.append(job)

    t0 = time.time()
    patched_targets = 0
    patched_containers = 0
    patched_textures = 0
    errors: list[dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_execute_one_job, job, key) for job in prepared_jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            vp, c_cnt, t_cnt, err = fut.result()
            if err:
                errors.append({"vpath": vp, "error": err})
            elif t_cnt > 0:
                patched_targets += 1
                patched_containers += c_cnt
                patched_textures += t_cnt
            if progress_cb:
                progress_cb(
                    done,
                    len(prepared_jobs),
                    f"Patched {patched_textures} textures ({done}/{len(prepared_jobs)} targets).",
                )

    added_flags = ensure_commandline_flags(game_dir, backup_root, state)
    state["installed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    state["patched_targets"] = patched_targets
    state["patched_containers"] = patched_containers
    state["patched_textures"] = patched_textures
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    return {
        "game_dir": str(game_dir),
        "edition": info.edition,
        "file_version": info.file_version,
        "is_laa": info.is_laa,
        "has_fusionfix": info.has_fusionfix,
        "mode": resolved_mode,
        "targets_processed": len(prepared_jobs),
        "patched_targets": patched_targets,
        "patched_containers": patched_containers,
        "patched_textures": patched_textures,
        "added_commandline_flags": added_flags,
        "error_count": len(errors),
        "errors": errors,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def uninstall_textures(
    game_dir: Path, progress_cb: Callable[[int, int, str], None] | None = None
) -> dict:
    """Restore backed-up files and remove texture overrides from game_dir."""
    backup_root = game_dir / BACKUP_DIR_NAME
    state_path = backup_root / STATE_FILE_NAME
    if not state_path.is_file():
        raise FileNotFoundError(
            f"No installation state found at {state_path}. Nothing to uninstall."
        )

    state = json.loads(state_path.read_text(encoding="utf-8"))
    backed_up: list[str] = state.get("backed_up", [])
    created: list[str] = state.get("created", [])
    total = len(backed_up) + len(created)
    restored = 0
    removed = 0
    done = 0

    for rel in backed_up:
        done += 1
        b_file = backup_root / "files" / rel
        dst = game_dir / rel
        if b_file.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(b_file, dst)
            restored += 1
        if progress_cb:
            progress_cb(done, total, f"Restoring {rel}.")

    for rel in created:
        done += 1
        dst = game_dir / rel
        if dst.is_file():
            dst.unlink()
            removed += 1
        # Prune empty directories left under update/
        cur = dst.parent
        update_root = game_dir / "update"
        while cur != update_root and cur != game_dir and cur.exists():
            try:
                cur.rmdir()
            except OSError:
                break
            cur = cur.parent
        if progress_cb:
            progress_cb(done, total, f"Removing {rel}.")

    cmd_orig = backup_root / "commandline.txt.orig"
    cmd_path = game_dir / "commandline.txt"
    if state.get("commandline_original") and cmd_orig.is_file():
        shutil.copy2(cmd_orig, cmd_path)
    elif state.get("commandline_created") and cmd_path.is_file():
        cmd_path.unlink()

    shutil.rmtree(backup_root, ignore_errors=True)
    return {
        "game_dir": str(game_dir),
        "restored_files": restored,
        "removed_files": removed,
    }


def launch_gui(default_dds_dir: Path) -> int:
    """Launch a simple Tkinter installer window for non-technical end users."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("GTA IV 2x HD Texture Pack Installer")
    root.geometry("680x440")
    root.resizable(False, False)

    detected = discover_game_dirs()
    initial_game = str(detected[0]) if detected else ""

    game_var = tk.StringVar(value=initial_game)
    dds_var = tk.StringVar(value=str(default_dds_dir))
    mode_var = tk.StringVar(value="auto")
    info_var = tk.StringVar(value="Select your Grand Theft Auto IV folder to begin.")
    status_var = tk.StringVar(value="Ready.")

    def refresh_info(*_args: object) -> None:
        gpath = Path(game_var.get().strip())
        if not gpath.is_dir():
            info_var.set("Folder does not exist.")
            return
        info = rg.detect_game_installation(gpath)
        if info.exe_path is None:
            info_var.set("GTAIV.exe or EFLC.exe not found in this folder.")
            return
        rmode = resolve_install_mode(info, mode_var.get())
        ff_str = (
            "Installed (non-destructive update/)"
            if info.has_fusionfix
            else "Not installed (direct patch + backup)"
        )
        laa_str = (
            "4GB LAA Enabled" if info.is_laa else "Not LAA (4GB Patch recommended)"
        )
        info_var.set(
            f"Detected: {info.edition} v{info.file_version} ({info.exe_name})\n"
            f"FusionFix: {ff_str} | Memory: {laa_str}\n"
            f"Install strategy: {rmode} | Texture Quality: High = 2x, Medium = 1x"
        )

    def browse_game() -> None:
        chosen = filedialog.askdirectory(title="Select Grand Theft Auto IV Folder")
        if chosen:
            game_var.set(chosen)

    def set_busy(busy: bool) -> None:
        state_val = "disabled" if busy else "normal"
        install_btn.config(state=state_val)
        uninstall_btn.config(state=state_val)
        browse_btn.config(state=state_val)

    def on_install() -> None:
        gpath = Path(game_var.get().strip())
        dpath = Path(dds_var.get().strip())
        if not gpath.is_dir():
            messagebox.showerror("Error", "Please select a valid GTA IV game folder.")
            return
        if not (dpath / "manifest.csv").is_file():
            messagebox.showerror(
                "Error",
                f"DDS texture pack manifest not found in:\n{dpath}\nRun convert_to_dds.py first.",
            )
            return
        set_busy(True)
        progress["value"] = 0

        def worker() -> None:
            def cb(done: int, total: int, msg: str) -> None:
                pct = (done / total * 100.0) if total > 0 else 0.0
                root.after(
                    0, lambda: (progress.configure(value=pct), status_var.set(msg))
                )

            try:
                res = install_textures(
                    gpath,
                    dpath,
                    mode=mode_var.get(),
                    workers=min(8, os.cpu_count() or 4),
                    progress_cb=cb,
                )

                def done_ui() -> None:
                    set_busy(False)
                    refresh_info()
                    if res["error_count"]:
                        messagebox.showwarning(
                            "Completed with warnings",
                            f"Patched {res['patched_textures']} textures across "
                            f"{res['patched_containers']} containers in {res['elapsed_seconds']}s.\n"
                            f"Errors: {res['error_count']}.",
                        )
                    else:
                        laa_note = (
                            ""
                            if res["is_laa"]
                            else "\n\nTip: Your legacy executable is not Large Address Aware. Applying the 4GB Patch is recommended for best stability."
                        )
                        messagebox.showinfo(
                            "Installation Complete",
                            f"Successfully installed {res['patched_textures']} upscaled 2x textures!\n\n"
                            f"Edition: {res['edition']} (v{res['file_version']})\n"
                            f"Mode: {res['mode']}\n"
                            f"Time: {res['elapsed_seconds']}s\n\n"
                            f"In-game Texture Quality: High = 2x HD, Medium = 1x Original.{laa_note}",
                        )

                root.after(0, done_ui)
            except (OSError, ValueError, RuntimeError) as exc:
                err_msg = str(exc)
                root.after(
                    0,
                    lambda msg=err_msg: (
                        set_busy(False),
                        status_var.set(f"Error: {msg}"),
                        messagebox.showerror("Installation Failed", msg),
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def on_uninstall() -> None:
        gpath = Path(game_var.get().strip())
        if not (gpath / BACKUP_DIR_NAME / STATE_FILE_NAME).is_file():
            messagebox.showinfo(
                "Not Installed", "No backup/install state found in this game folder."
            )
            return
        if not messagebox.askyesno(
            "Confirm Uninstall",
            "Restore original files and remove 2x HD texture overrides from this folder?",
        ):
            return
        set_busy(True)

        def worker() -> None:
            def cb(done: int, total: int, msg: str) -> None:
                pct = (done / total * 100.0) if total > 0 else 0.0
                root.after(
                    0, lambda: (progress.configure(value=pct), status_var.set(msg))
                )

            try:
                res = uninstall_textures(gpath, progress_cb=cb)
                root.after(
                    0,
                    lambda: (
                        set_busy(False),
                        status_var.set("Uninstall complete."),
                        messagebox.showinfo(
                            "Uninstalled",
                            f"Restored {res['restored_files']} backed-up files and "
                            f"removed {res['removed_files']} override files.",
                        ),
                    ),
                )
            except (OSError, ValueError, RuntimeError) as exc:
                err_msg = str(exc)
                root.after(
                    0,
                    lambda msg=err_msg: (
                        set_busy(False),
                        messagebox.showerror("Uninstall Failed", msg),
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)

    ttk.Label(
        frame,
        text="Grand Theft Auto IV 2x AI Upscaled Texture Pack",
        font=("Segoe UI", 13, "bold"),
    ).pack(anchor="w")
    ttk.Label(
        frame,
        text="Works across Base (1.0.4.0-1.0.8.0), EFLC (1.1.2.0+), and The Complete Edition.",
    ).pack(anchor="w", pady=(2, 12))

    ttk.Label(frame, text="GTA IV Game Folder:").pack(anchor="w")
    row1 = ttk.Frame(frame)
    row1.pack(fill="x", pady=(2, 8))
    ttk.Entry(row1, textvariable=game_var).pack(side="left", fill="x", expand=True)
    browse_btn = ttk.Button(row1, text="Browse...", command=browse_game)
    browse_btn.pack(side="left", padx=(8, 0))

    ttk.Label(frame, text="Installation Mode:").pack(anchor="w")
    row_mode = ttk.Frame(frame)
    row_mode.pack(fill="x", pady=(2, 10))
    for label, val in (
        ("Automatic (Recommended)", "auto"),
        ("FusionFix update/", "update"),
        ("Direct (with backup)", "direct"),
    ):
        ttk.Radiobutton(
            row_mode, text=label, variable=mode_var, value=val, command=refresh_info
        ).pack(side="left", padx=(0, 14))

    info_box = ttk.LabelFrame(frame, text="Detected Installation", padding=10)
    info_box.pack(fill="x", pady=(0, 12))
    ttk.Label(info_box, textvariable=info_var, justify="left").pack(anchor="w")

    progress = ttk.Progressbar(frame, mode="determinate", maximum=100)
    progress.pack(fill="x", pady=(4, 4))
    ttk.Label(frame, textvariable=status_var).pack(anchor="w", pady=(0, 12))

    btn_row = ttk.Frame(frame)
    btn_row.pack(fill="x")
    install_btn = ttk.Button(btn_row, text="Install 2x Textures", command=on_install)
    install_btn.pack(side="left")
    uninstall_btn = ttk.Button(
        btn_row, text="Uninstall / Restore Originals", command=on_uninstall
    )
    uninstall_btn.pack(side="left", padx=(10, 0))

    game_var.trace_add("write", refresh_info)
    refresh_info()
    root.mainloop()
    return 0


def parse_args(repo_root: Path) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Install or uninstall 2x upscaled GTA IV DDS textures."
    )
    parser.add_argument(
        "--game",
        default=os.environ.get("GTA4_GAME_DIR", ""),
        help="Path to the Grand Theft Auto IV directory (auto-detected if omitted).",
    )
    parser.add_argument(
        "--dds",
        default=str(repo_root / "dds-textures"),
        help="Path to converted dds-textures directory.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "update", "direct"),
        default="auto",
        help="Override mode: auto (FusionFix update/ if installed), update, or direct.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Parallel archive processing workers.",
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Restore original files and remove texture overrides.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Detect edition and print installation plan without modifying files.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the graphical installer window.",
    )
    return parser.parse_args()


def main() -> int:
    """Run GUI or CLI texture installation/uninstallation."""
    repo_root = Path(__file__).resolve().parent.parent
    args = parse_args(repo_root)
    dds_dir = Path(args.dds).resolve()

    if args.gui or (not args.game and not args.uninstall and not args.dry_run):
        return launch_gui(dds_dir)

    if args.game:
        game_dir = Path(args.game).resolve()
    else:
        found = discover_game_dirs()
        if not found:
            print(
                "Error: Could not auto-detect GTA IV. Specify --game or set GTA4_GAME_DIR.",
                file=sys.stderr,
            )
            return 1
        game_dir = found[0]
        print(f"Auto-detected game folder: {game_dir}")

    if not game_dir.is_dir():
        print(f"Error: Game directory not found: {game_dir}.", file=sys.stderr)
        return 1

    log_dir = repo_root / ".agent-local" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.uninstall:
        res = uninstall_textures(game_dir)
        (log_dir / "install_textures.log").write_text(
            json.dumps(res, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"Uninstalled from {game_dir}: restored {res['restored_files']} files, "
            f"removed {res['removed_files']} override files."
        )
        return 0

    if not (dds_dir / "manifest.csv").is_file():
        print(
            f"Error: DDS manifest not found in {dds_dir}. Run scripts/convert_to_dds.py first.",
            file=sys.stderr,
        )
        return 1

    last_print = [0.0]

    def cli_progress(done: int, total: int, msg: str) -> None:
        now = time.time()
        if done == total or now - last_print[0] >= 5.0:
            last_print[0] = now
            print(f"[{done}/{total}] {msg}")

    summary = install_textures(
        game_dir=game_dir,
        dds_dir=dds_dir,
        mode=args.mode,
        workers=args.workers,
        dry_run=args.dry_run,
        progress_cb=None if args.dry_run else cli_progress,
    )
    if not args.dry_run:
        (log_dir / "install_textures.log").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("error_count", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
