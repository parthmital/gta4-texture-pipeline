# GTA IV Texture Pipeline

A repo-local texture extraction, 2x AI upscaling, D3D9 DDS conversion, and cross-edition installation pipeline for Grand Theft Auto IV, built with OpenRAGE, Kaggle GPU T4 x2 notebooks, DirectXTex `texconv.exe`, and a pure-Python RAGE archive packer supporting FusionFix `update/` overrides and vanilla backups.

## Table of Contents

- [Step-by-Step Player Installation Guide](#step-by-step-player-installation-guide)
- [Quick Start](#quick-start)
- [Tech Stack](#tech-stack)
- [Structure](#structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Environment Variables](#environment-variables)
- [Scripts](#scripts)
- [Notebooks](#notebooks)
- [Testing](#testing)
- [Metrics](#metrics)
- [Troubleshooting](#troubleshooting)
- [Known Limitations](#known-limitations)
- [Documentation](#documentation)

## Step-by-Step Player Installation Guide

Follow these steps if you just want to install the 2x HD textures into Grand Theft Auto IV on Windows without using any coding tools.

### Before You Start

1. Make sure Grand Theft Auto IV is already installed on your PC (`The Complete Edition`, `Episodes from Liberty City`, or `1.0.0.4` through `1.0.8.0`).
2. Optional (recommended): install [FusionFix](https://github.com/ThirteenAG/GTAIV.EFLC.FusionFix/releases) first. With FusionFix installed, textures load safely from the `update/` folder without modifying your original game archives. Without FusionFix, the installer automatically backs up your files before making changes.
3. Install [Python 3.10 or newer](https://www.python.org/downloads/) on Windows. On the first screen of the Python setup window, tick the checkbox at the bottom that says **Add python.exe to PATH**.
4. Check that you have at least `45 GB` of free space on the drive where your game lives.

### Step 1: Download This Folder

1. On the GitHub page, click the green **Code** button near the top right and choose **Download ZIP**.
2. Right-click the downloaded ZIP file, choose **Extract All...**, and extract it to a simple folder path such as `D:\gta4-texture-pipeline`.

### Step 2: Add the Game Texture Files (`dds-textures/assets/`)

GitHub excludes the large game texture binary files (`extracted-textures/assets/`, `upscaled-textures/assets/`, and `dds-textures/assets/`).

- If you downloaded a shared `dds-textures` release or pack archive separately, extract its `assets` folder directly into `dds-textures\assets\` inside this folder so `dds-textures\manifest.csv` and `dds-textures\assets\` sit next to each other.
- If you do not have a pre-converted `dds-textures` folder yet, build your own copy from your game files by following [Quick Start](#quick-start) below first.

### Step 3: Run the Easy Windows Installer

1. Open the extracted repository folder and double-click [Install GTA IV HD Textures.bat](Install%20GTA%20IV%20HD%20Textures.bat).
2. Wait briefly on the first launch while the script prepares its local environment and opens the **GTA IV 2x HD Texture Pack Installer** window.
3. Look at the **GTA IV Game Folder:** box and the **Detected Installation** box below it:
   - If the installer already found your game, check that the folder path matches the copy you play.
   - If the box is empty or points to the wrong copy, click **Browse...** and select the folder that contains `GTAIV.exe` or `EFLC.exe` (for example `D:\Games\Grand Theft Auto IV` or `C:\Program Files (x86)\Steam\steamapps\common\Grand Theft Auto IV\GTAIV`).
4. Keep **Installation Mode:** set to **Automatic (Recommended)**.
5. Click **Install 2x Textures** and wait for the progress bar to reach 100% (roughly `20 minutes` for all `139,286` active textures).
6. When the **Installation Complete** box appears, click **OK** and close the installer. The tool automatically writes `-nomemrestrict` and `-norestrictions` into `commandline.txt` inside your game folder so GTA IV can load higher-resolution textures cleanly.

### Step 4: Choose Your Texture Quality In-Game

1. Start Grand Theft Auto IV as normal.
2. Open **Options -> Graphics** and set **Texture Quality** to **High** to see the full 2x HD textures.
3. If your graphics card runs low on video memory later, set **Texture Quality** to **Medium** to switch back to original 1x detail immediately, or **Low** for 0.5x detail.

### How to Uninstall Later

1. Double-click [Install GTA IV HD Textures.bat](Install%20GTA%20IV%20HD%20Textures.bat) again.
2. Confirm your game folder is selected and click **Uninstall / Restore Originals**, then confirm **Yes**.
3. Wait until the **Uninstalled** pop-up confirms all original files are restored and all override files are removed.

## Quick Start

1. Download `openrage-v0.8.0-windows-x86_64.zip` (SHA256 `e02b2d1cba56f36d3cbfbba10378d50c37757dcdf926380ad58faf1cf62a0d92`, recorded in `.agent-local/downloads/SHA256SUMS.txt`) and unpack it into `.agent-local/tools/openrage/openrage-v0.8.0-windows-x86_64/`.
2. Run the full extraction from the repository root:

   ```powershell
   .venv/Scripts/python scripts/extract_all_textures.py --game "D:\Games\Grand Theft Auto IV"
   ```

   Expected result: extracts all `.wtd` and embedded `.wdr` textures as PNG files under `extracted-textures/assets/<container_vpath>/<texture_name>.png`, and writes `extracted-textures/manifest.csv`, `extracted-textures/summary.json`, `extracted-textures/errors.csv`, and `.agent-local/logs/extract_all_textures.log`.

3. Package `extracted-textures/` (`assets/` and `manifest.csv`, `17.77 GB` / `16.55 GiB`) and upload it as a Kaggle Dataset.
4. Run all eight shard notebooks (`notebooks/gta4-upscale-01-shard1.ipynb` through `notebooks/gta4-upscale-08-shard8.ipynb`) on Kaggle with **GPU T4 x2** and **Internet On**, then unpack each shard's `outputs.zip` into `notebooks/gta4-upscale-0X-shardX/` (or merge into `upscaled-textures/`).
5. Download DirectXTex `may2026` `texconv.exe` (SHA256 `DCFDEC10244E02CF5037FBA089C55FB7E1326B1C8181742D77D15FA5CB5EEF06`) into `.agent-local/tools/directxtex/texconv.exe` and convert all upscaled PNGs to GTA-IV-compatible D3D9 DDS files:

   ```powershell
   .venv/Scripts/python scripts/convert_to_dds.py
   ```

   Expected result: writes `139,451` DDS files under `dds-textures/assets/` with `orig_mip_levels + 1` mipmaps when `orig_mip_levels > 1` (and `1` when `1`), `dds-textures/manifest.csv`, and `dds-textures/summary.json`.

6. Install the HD textures into any GTA IV edition (`Complete Edition 1.2.0.x`, `EFLC 1.1.2.0`/`1.1.3.0`, or `1.0.0.4` through `1.0.8.0`) by double-clicking [Install GTA IV HD Textures.bat](Install%20GTA%20IV%20HD%20Textures.bat) for the graphical installer or running the CLI:

   ```powershell
   .venv/Scripts/python scripts/install_textures.py --game "D:\Games\Grand Theft Auto IV"
   ```

   In-game under **Graphics -> Texture Quality**, **High** loads Mip `0` (2x upscaled), **Medium** loads Mip `1` (1x vanilla resolution), and **Low** loads Mip `2` (0.5x). Use `--uninstall` (or the GUI **Uninstall** button) to remove all overrides and restore any backed-up files cleanly.

7. Regenerate all eight notebooks after editing `scripts/build_kaggle_notebooks.py`:

   ```powershell
   .venv/Scripts/python scripts/build_kaggle_notebooks.py
   ```

   Expected result: writes 8 validated `nbformat` 4.5 notebooks (`23` cells each) under `notebooks/`.

## Tech Stack

| Component               | Version               | Purpose                                                               | Where used                        |
| ----------------------- | --------------------- | --------------------------------------------------------------------- | --------------------------------- |
| Python                  | 3.13.18               | Local extraction, DDS conversion, RAGE archive packing, GUI installer | `.venv/`, `scripts/`, `tests/`    |
| OpenRAGE                | v0.8.0                | Archive reader, `.wtd`/`.wdr` texture exporter, archive verifier      | `.agent-local/tools/openrage/`    |
| DirectXTex (`texconv`)  | `may2026`             | Legacy `-dx9` DDS conversion (`DXT1`/`DXT3`/`DXT5`/`BGRA`/`L8` mips)  | `.agent-local/tools/directxtex/`  |
| `cryptography`          | 51.0.1                | Pure-Python AES-256-ECB key extraction and RPF2 encryption            | `.venv/`, `scripts/rage_gta4.py`  |
| Tkinter                 | Python stdlib         | Zero-dependency end-user graphical installer and uninstaller          | `scripts/install_textures.py`     |
| `nbformat`              | 5.11.1                | Notebook serialization and schema v4.5 validation                     | `.venv/`, `scripts/`              |
| `ruff`                  | 0.17.6                | Python static lint checks                                             | `.venv/`                          |
| `black`                 | 26.12.0               | Python code formatting checks                                         | `.venv/`                          |
| `spandrel` + PyTorch    | `spandrel==0.4.2`     | FP16/FP32 super-resolution inference on Kaggle GPU T4 x2              | `notebooks/`                      |
| FusionFix OverLoader    | Installed in game dir | Non-destructive `update/` override loader when present                | `Grand Theft Auto IV/update/`     |

## Structure

```text
gta4-texture-pipeline/
  .agent-local/
    downloads/
    logs/
    output/
    scripts/
    tmp/
    tools/
  .cache/
  .venv/
  dds-textures/
    assets/
    manifest.csv
    summary.json
  extracted-textures/
    assets/
    errors.csv
    manifest.csv
    summary.json
  notebooks/
    gta4-upscale-01-shard1.ipynb
    gta4-upscale-02-shard2.ipynb
    gta4-upscale-03-shard3.ipynb
    gta4-upscale-04-shard4.ipynb
    gta4-upscale-05-shard5.ipynb
    gta4-upscale-06-shard6.ipynb
    gta4-upscale-07-shard7.ipynb
    gta4-upscale-08-shard8.ipynb
  scripts/
    build_kaggle_notebooks.py
    convert_to_dds.py
    extract_all_textures.py
    install_textures.py
    rage_gta4.py
  tests/
    test_install_textures.py
    test_rage_gta4.py
  upscaled-textures/
  .gitignore
  AGENTS.md
  Install GTA IV HD Textures.bat
  README.md
  RESEARCH.md
  requirements.txt
```

- `scripts/`, `tests/`, `notebooks/`, `requirements.txt`, and `Install GTA IV HD Textures.bat` hold tracked source code, tests, notebooks, and launcher files.
- `extracted-textures/` (`manifest.csv`, `summary.json`, `errors.csv`), `dds-textures/` (`manifest.csv`, `summary.json`), and `notebooks/gta4-upscale-0X-shardX/` (`plots/`, `metrics/`, `logs/`, `manifest_shard_*.csv`, `__notebook__.ipynb`) remain tracked for reproducibility and GitHub plot rendering.
- `.venv/`, `.agent-local/`, `.cache/`, `.ruff_cache/`, `/extracted-textures/assets/`, `/upscaled-textures/assets/`, `/notebooks/*/upscaled-textures/assets/`, `/dds-textures/assets/`, and `*.zip` are ignored in `.gitignore`.

## Prerequisites

- Windows 10 or 11 with Grand Theft Auto IV (`Complete Edition 1.2.0.x`, `EFLC`, or `1.0.0.4` through `1.0.8.0`) installed.
- Python 3.10 or newer installed on the host (`3.13` tested locally).
- OpenRAGE `v0.8.0` in `.agent-local/tools/openrage/openrage-v0.8.0-windows-x86_64/openrage.exe` (only needed for extraction and archive verification).
- DirectXTex `may2026` `texconv.exe` in `.agent-local/tools/directxtex/texconv.exe` (only needed for converting upscaled PNGs to DDS).
- A Kaggle account with GPU T4 x2 access and Internet enabled for running the upscaling notebooks from scratch.

## Installation

For non-technical end users with `dds-textures/assets/` ready, follow [Step-by-Step Player Installation Guide](#step-by-step-player-installation-guide) above ([Install GTA IV HD Textures.bat](Install%20GTA%20IV%20HD%20Textures.bat) creates `.venv/` automatically and installs `cryptography>=42.0.0` from [requirements.txt](requirements.txt)).

For developers and maintainers running all pipeline stages and checks:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt nbformat ruff black
```

## Environment Variables

| Name                      | Required | Purpose                                                                 | Format                   | Example                        | Default             | Security notes            |
| ------------------------- | -------- | ----------------------------------------------------------------------- | ------------------------ | ------------------------------ | ------------------- | ------------------------- |
| `GTA4_GAME_DIR`           | Optional | Path to the Grand Theft Auto IV folder when `--game` is omitted         | Windows filesystem path  | `D:\Games\Grand Theft Auto IV` | Empty string (`""`) | Local path only           |
| `PYTORCH_CUDA_ALLOC_CONF` | Optional | Enables expandable CUDA segments inside Kaggle notebooks when supported | PyTorch allocator config | `expandable_segments:True`     | Probed at startup   | Set automatically in code |
| `CUDA_VISIBLE_DEVICES`    | Optional | Pins `gpu0` and `gpu1` worker subprocesses to separate T4 GPUs          | GPU index (`0` or `1`)   | `0`                            | Host default        | Set automatically in code |

## Scripts

- [scripts/extract_all_textures.py](scripts/extract_all_textures.py): Scans all `.img`, `.rpf`, and loose `.wtd` files under `--game` (or `GTA4_GAME_DIR`), exports `.wtd` and embedded `.wdr` textures to PNG via OpenRAGE (sanitizing FusionFix `memory:$...:` RSC5 names when needed), and writes `manifest.csv`, `summary.json`, and `errors.csv`. Supports `--openrage`, `--out`, `--workers` (default `16`), `--limit` (default `0`), and `--containers`.
- [scripts/build_kaggle_notebooks.py](scripts/build_kaggle_notebooks.py): Generates all eight deterministic LPT-sharded Kaggle notebooks under `--out-dir` (default `notebooks/`) using `nbformat` 4.5 with LF line endings and preserved cell IDs.
- [scripts/convert_to_dds.py](scripts/convert_to_dds.py): Indexes all 139,451 upscaled PNGs across `notebooks/gta4-upscale-01-shard1` through `08` (or a merged `upscaled-textures/` folder), converts each texture with `texconv.exe` (`-dx9 --ignore-srgb -sepalpha --single-proc`) to its original D3D9 pixel format (`DXT1`/`BC1`, `DXT3`/`BC2`, `DXT5`/`BC3`, `BGRA`/`B8G8R8A8_UNORM`, or `L8`/`R8_UNORM`) with `orig_mip_levels + 1` mipmaps when `orig_mip_levels > 1`, validates every DDS header, and writes `dds-textures/manifest.csv` and `dds-textures/summary.json`.
- [scripts/rage_gta4.py](scripts/rage_gta4.py): Pure-Python RAGE parser and repacker supporting AES-256-ECB key extraction from `GTAIV.exe` or `EFLC.exe` (via SHA-1 key probe), `IMG3`, `RPF2`, `RSC5`, `.wtd` texture dictionaries, embedded `.wdr` shader texture dictionaries, legacy DDS parsing, and GTA IV edition detection (`1.0.0.4` through `1.2.0.x`).
- [scripts/install_textures.py](scripts/install_textures.py): Auto-discovers GTA IV installations via registry and standard Steam/Rockstar/GOG/D-drive paths, installs upscaled DDS containers via FusionFix `update/` OverLoader (merging base DDS fallbacks onto existing `65` overlapping `update/` files) or backed-up `direct` mode with full `.gta4-hd-textures-backup/` rollback, appends `-nomemrestrict` and `-norestrictions` to `commandline.txt`, and supports `--gui`, `--mode auto|update|direct`, `--workers`, `--dry-run`, and `--uninstall`.
- [Install GTA IV HD Textures.bat](Install%20GTA%20IV%20HD%20Textures.bat): End-user Windows batch launcher that bootstraps `.venv/` if absent and opens the graphical installer.

## Notebooks

All eight notebooks (`notebooks/gta4-upscale-01-shard1.ipynb` through `notebooks/gta4-upscale-08-shard8.ipynb`) contain `23` cells and completed post-fix Kaggle GPU T4 x2 runs (`Python 3.13.16`, `PyTorch 2.11.0+cu130`, `CUDA 13.0`, `2 x Tesla T4 15.64 GB`). Unpacked Kaggle outputs reside under `notebooks/gta4-upscale-01-shard1/` through `08/` (metrics, logs, plots, shard CSVs, and executed `__notebook__.ipynb` files are tracked in Git, while raw 2x PNG files under `upscaled-textures/assets/` are ignored).

Each notebook runs the same 11-section pipeline on its deterministic LPT shard of `manifest.csv`:

| Cells | Section                                   | Purpose and key parameters                                                                                                                                                                | Saved outputs produced when run on Kaggle                                               |
| ----- | ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| 0     | Overview                                  | States shard goal, 8-shard LPT split rationale (`~11.06 GB` `outputs.zip`), model routing, and required Kaggle settings (`GPU T4 x2`, `Internet On`).                                     | Markdown only                                                                           |
| 1-2   | 1. Setup and Hardware Check               | Probes `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` support, defines `log`/`heartbeat`/`progress`/`guard`, installs `spandrel==0.4.2`, asserts `2` GPUs and `>= 12.0 GB` free disk. | `logs/notebook.log`, `logs/stacks.log`                                                  |
| 3-4   | 2. Configuration and Budget               | Sets `SHARD_INDEX` (`0..7`), `BUDGET_SEC=38880` (`10.8 h`), `TILE_SIZE=544`, `NORMAL_TILE_SIZE=544` (probed), `TILE_OVERLAP=24`, `SEAM_PAD=16`, `PNG_COMPRESSION=4`.                      | None                                                                                    |
| 5-6   | 3. Data Discovery and LPT Sharding        | Locates `/kaggle/input/` dataset via shallow BFS (skipping `assets/`), assigns textures across 8 shards by pixel area, verifies PNGs in parallel.                                         | `metrics/shard_XX_input_manifest.csv`                                                   |
| 7-8   | 4. Exploratory Data Analysis              | Computes shard resolution, category, pixel-format, and 8-shard load balance charts.                                                                                                       | `plots/shard_XX_eda.png`                                                                |
| 9-10  | 5. Model Download and Verification        | Downloads the 4 checkpoints from [RESEARCH.md](RESEARCH.md#2x-ai-texture-upscaling-stack-for-kaggle-gpu-t4-x2-2026-12-07) with retries and checks `supports_half`.                        | `weights/*.pth`, `weights/*.safetensors`                                                |
| 11-12 | 6. Quality Benchmark and Ablation         | Evaluates `Bicubic 2x`, `alpha_2x`, `ui_2x` (FP32 contiguous), `game_2x` (native FP16), `normal_4x`, and BC3 alpha ablation with warmup before timing.                                    | `metrics/shard_XX_benchmark.json`, `plots/shard_XX_benchmark.png`                       |
| 13-14 | 7. VRAM Batch Probe and Timing Plan       | Probes max batch sizes across area buckets (`96` to `544`, `n96` to `n544`) at `<= 85%` T4 VRAM with all 4 models loaded, plus a stratified 64-texture pilot.                             | Console/log timing projection                                                           |
| 15-16 | 8. Dual-GPU Worker Module                 | Writes `/kaggle/working/src/upscale_worker.py` (`%%writefile`) for `flock` work-stealing, native `.half()` + FP32 UI, 3-mode normals, `alpha >= 64` bleed, per-axis wrap, cosine tiling.  | `src/upscale_worker.py`                                                                 |
| 17-18 | 9. Parallel T4 x2 Execution and Watchdog  | Builds area-bucketed descending-cost chunks, pre-creates folders, runs `gpu0` and `gpu1` via `flock` cursor, relays logs with MPix ETA, merges CSVs.                                      | `upscaled-textures/manifest_shard_XX.csv`, `metrics/shard_XX_summary.json`, worker logs |
| 19-20 | 10. Output Verification and Visualisation | Audits all PNG headers (`2x` dims), verifies `rgb_tangent`/`dxt5_nm_0g0a`/`rg0_alpha` normals, checks all `ui_2x`/`debug_nearest` PSNRs, plots telemetry and fixed-checkerboard showcase. | `metrics/shard_XX_verification.json`, `plots/shard_XX_telemetry.png`, `_showcase.png`   |
| 21-22 | 11. Final Output Archive and Download     | Removes `weights/`, `src/`, and chunk cursor files, streams `upscaled-textures/assets/` into `outputs.zip` (unlinking PNGs after flushing), writes `logs/` last, verifies entry count.    | `metrics/shard_XX_failures.json`, `outputs.zip`                                         |

### Downloaded Kaggle Output Walkthrough (All 8 Shards, Post-Fix Run)

All 8 shards completed with `0` errors across all `139,451` textures (`14,602.7` in-MPix -> `58,410.8` out-MPix, `88.502 GB` of 2x PNGs total, `328.61 min` cumulative dual-T4 runtime, `~41.08 min` mean per shard):

| Shard | Textures Ok | Errors | Input GB | Output GB | Elapsed (min) | Combined MPix/s | `gpu0` / `gpu1` Textures | `2xAoMR MoSR` PSNR (dB) | `4x-Normal-RG0-BC1` PSNR (dB) | UI Debug Min PSNR (dB) |
| ----- | ----------- | ------ | -------- | --------- | ------------- | --------------- | ------------------------ | ----------------------- | ----------------------------- | ---------------------- |
| 1     | 17,432      | 0      | 2.214    | 11.058    | 39.58         | 0.769           | 8,644 / 8,788            | 38.795                  | 33.658                        | 31.18 (`19` checked)   |
| 2     | 17,430      | 0      | 2.215    | 11.052    | 41.92         | 0.726           | 9,057 / 8,373            | 37.326                  | 34.993                        | 27.06 (`17` checked)   |
| 3     | 17,430      | 0      | 2.226    | 11.070    | 40.65         | 0.748           | 8,768 / 8,662            | 38.614                  | 27.238                        | 32.52 (`19` checked)   |
| 4     | 17,432      | 0      | 2.220    | 11.050    | 40.25         | 0.756           | 8,342 / 9,090            | 38.525                  | 38.398                        | 30.24 (`16` checked)   |
| 5     | 17,431      | 0      | 2.217    | 11.083    | 40.55         | 0.750           | 8,598 / 8,833            | 42.020                  | 31.292                        | 34.67 (`20` checked)   |
| 6     | 17,431      | 0      | 2.223    | 11.085    | 42.42         | 0.717           | 8,531 / 8,900            | 38.112                  | 39.663                        | 32.52 (`20` checked)   |
| 7     | 17,433      | 0      | 2.222    | 11.059    | 41.22         | 0.738           | 9,098 / 8,335            | 36.690                  | 33.334                        | 30.24 (`19` checked)   |
| 8     | 17,432      | 0      | 2.209    | 11.045    | 42.02         | 0.724           | 8,481 / 8,951            | 37.280                  | 35.514                        | 30.65 (`20` checked)   |

Every shard also verified `100%` PNG header dimensions, `1.0003` to `1.0004` median RGB normal unit length (`50` samples/shard), `158/158` `dxt5_nm_0g0a` swizzled BC3 normals (`15+15+25+24+12+19+31+17`), `8/8` `rg0_alpha` decal normals (`0+0+2+1+0+3+0+2`), and `50/50` 4-channel alpha preservation per shard. Output CSV manifests (`upscaled-textures/manifest_shard_01..08.csv`, `139,451` total rows) record `output_relpath`, `in_width`, `in_height`, `out_width`, `out_height`, `pixel_format`, `model_used`, `is_normal`, `has_alpha`, `pad_mode`, `out_bytes`, and `status`.

1. **Shard 1 (`gta4-upscale-01-shard1`)**: `17,432/17,432` ok (`11.058 GB`, `39.58 min`, `0.769 MPix/s`). Benchmark: `Bicubic 2x` `44.381 dB` (`0.092` sharpness), `2xNomosUni SPAN` `34.041 dB` (`0.255`), `2xPublic RealPLKSR-LN` `36.042 dB` (`1.019`), `2xAoMR MoSR` `38.795 dB` (`1.064`), `4x-Normal-RG0-BC1` `33.658 dB`.

   ![Shard 1 EDA](notebooks/gta4-upscale-01-shard1/plots/shard_01_eda.png)
   _Shard 1 input resolution, material category, pixel-format, and 8-shard balance charts (`17,432` textures)._

   ![Shard 1 Benchmark](notebooks/gta4-upscale-01-shard1/plots/shard_01_benchmark.png)
   _Shard 1 benchmark crops comparing Bicubic 2x, 2xNomosUni SPAN, 2xPublic RealPLKSR-LN (FP32), and 2xAoMR MoSR._

   ![Shard 1 Telemetry](notebooks/gta4-upscale-01-shard1/plots/shard_01_telemetry.png)
   _Shard 1 execution telemetry showing model counts, per-axis wrap vs reflect padding, PNG sizes, and GPU load balance._

   ![Shard 1 Showcase](notebooks/gta4-upscale-01-shard1/plots/shard_01_showcase.png)
   _Shard 1 before-and-after 2x crops across diffuse, normal map, aligned alpha cutout (`1024x1024`), and signage detail._

2. **Shard 2 (`gta4-upscale-02-shard2`)**: `17,430/17,430` ok (`11.052 GB`, `41.92 min`, `0.726 MPix/s`). Benchmark: `Bicubic 2x` `43.278 dB` (`0.089` sharpness), `2xNomosUni SPAN` `33.644 dB` (`0.237`), `2xPublic RealPLKSR-LN` `34.936 dB` (`0.659`), `2xAoMR MoSR` `37.326 dB` (`0.732`), `4x-Normal-RG0-BC1` `34.993 dB`.

   ![Shard 2 EDA](notebooks/gta4-upscale-02-shard2/plots/shard_02_eda.png)
   _Shard 2 input resolution, material category, pixel-format, and 8-shard balance charts (`17,430` textures)._

   ![Shard 2 Benchmark](notebooks/gta4-upscale-02-shard2/plots/shard_02_benchmark.png)
   _Shard 2 benchmark crops comparing Bicubic 2x, 2xNomosUni SPAN, 2xPublic RealPLKSR-LN (FP32), and 2xAoMR MoSR._

   ![Shard 2 Telemetry](notebooks/gta4-upscale-02-shard2/plots/shard_02_telemetry.png)
   _Shard 2 execution telemetry showing model counts, padding modes, PNG sizes, and balanced GPU MPix throughput._

   ![Shard 2 Showcase](notebooks/gta4-upscale-02-shard2/plots/shard_02_showcase.png)
   _Shard 2 before-and-after 2x crops across diffuse, normal map, alpha cutout (`1024x1024`), and hull paint detail._

3. **Shard 3 (`gta4-upscale-03-shard3`)**: `17,430/17,430` ok (`11.070 GB`, `40.65 min`, `0.748 MPix/s`). Benchmark: `Bicubic 2x` `43.247 dB` (`0.090` sharpness), `2xNomosUni SPAN` `33.350 dB` (`0.253`), `2xPublic RealPLKSR-LN` `35.080 dB` (`0.583`), `2xAoMR MoSR` `38.614 dB` (`0.684`), `4x-Normal-RG0-BC1` `27.238 dB`.

   ![Shard 3 EDA](notebooks/gta4-upscale-03-shard3/plots/shard_03_eda.png)
   _Shard 3 input resolution, material category, pixel-format, and 8-shard balance charts (`17,430` textures)._

   ![Shard 3 Benchmark](notebooks/gta4-upscale-03-shard3/plots/shard_03_benchmark.png)
   _Shard 3 benchmark crops comparing Bicubic 2x, 2xNomosUni SPAN, 2xPublic RealPLKSR-LN (FP32), and 2xAoMR MoSR._

   ![Shard 3 Telemetry](notebooks/gta4-upscale-03-shard3/plots/shard_03_telemetry.png)
   _Shard 3 execution telemetry showing model routing, padding counts, output sizes, and GPU work-stealing balance._

   ![Shard 3 Showcase](notebooks/gta4-upscale-03-shard3/plots/shard_03_showcase.png)
   _Shard 3 before-and-after 2x crops showing concrete, window normal, folding fan alpha cutout, and glass reflection detail._

4. **Shard 4 (`gta4-upscale-04-shard4`)**: `17,432/17,432` ok (`11.050 GB`, `40.25 min`, `0.756 MPix/s`). Benchmark: `Bicubic 2x` `44.466 dB` (`0.099` sharpness), `2xNomosUni SPAN` `32.692 dB` (`0.274`), `2xPublic RealPLKSR-LN` `36.137 dB` (`0.698`), `2xAoMR MoSR` `38.525 dB` (`0.966`), `4x-Normal-RG0-BC1` `38.398 dB`.

   ![Shard 4 EDA](notebooks/gta4-upscale-04-shard4/plots/shard_04_eda.png)
   _Shard 4 input resolution, material category, pixel-format, and 8-shard balance charts (`17,432` textures)._

   ![Shard 4 Benchmark](notebooks/gta4-upscale-04-shard4/plots/shard_04_benchmark.png)
   _Shard 4 benchmark crops comparing Bicubic 2x, 2xNomosUni SPAN, 2xPublic RealPLKSR-LN (FP32), and 2xAoMR MoSR._

   ![Shard 4 Telemetry](notebooks/gta4-upscale-04-shard4/plots/shard_04_telemetry.png)
   _Shard 4 execution telemetry showing model routing, padding modes, PNG sizes, and GPU MPix balance._

   ![Shard 4 Showcase](notebooks/gta4-upscale-04-shard4/plots/shard_04_showcase.png)
   _Shard 4 before-and-after 2x crops across metal panel, leather button normal, dirt cutout, and wall textures._

5. **Shard 5 (`gta4-upscale-05-shard5`)**: `17,431/17,431` ok (`11.083 GB`, `40.55 min`, `0.750 MPix/s`). Benchmark: `Bicubic 2x` `49.351 dB` (`0.111` sharpness), `2xNomosUni SPAN` `35.348 dB` (`0.314`), `2xPublic RealPLKSR-LN` `38.735 dB` (`1.010`), `2xAoMR MoSR` `42.020 dB` (`1.282`), `4x-Normal-RG0-BC1` `31.292 dB`.

   ![Shard 5 EDA](notebooks/gta4-upscale-05-shard5/plots/shard_05_eda.png)
   _Shard 5 input resolution, material category, pixel-format, and 8-shard balance charts (`17,431` textures)._

   ![Shard 5 Benchmark](notebooks/gta4-upscale-05-shard5/plots/shard_05_benchmark.png)
   _Shard 5 benchmark crops comparing Bicubic 2x, 2xNomosUni SPAN, 2xPublic RealPLKSR-LN (FP32), and 2xAoMR MoSR._

   ![Shard 5 Telemetry](notebooks/gta4-upscale-05-shard5/plots/shard_05_telemetry.png)
   _Shard 5 execution telemetry showing near-equal `gpu0`/`gpu1` MPix allocation via `flock` work-stealing._

   ![Shard 5 Showcase](notebooks/gta4-upscale-05-shard5/plots/shard_05_showcase.png)
   _Shard 5 before-and-after 2x crops showing picture frame ornamentation, fabric folds normal, dirt overlay, and trim._

6. **Shard 6 (`gta4-upscale-06-shard6`)**: `17,431/17,431` ok (`11.085 GB`, `42.42 min`, `0.717 MPix/s`). Benchmark: `Bicubic 2x` `43.652 dB` (`0.096` sharpness), `2xNomosUni SPAN` `32.054 dB` (`0.280`), `2xPublic RealPLKSR-LN` `34.992 dB` (`0.360`), `2xAoMR MoSR` `38.112 dB` (`1.467`), `4x-Normal-RG0-BC1` `39.663 dB`.

   ![Shard 6 EDA](notebooks/gta4-upscale-06-shard6/plots/shard_06_eda.png)
   _Shard 6 input resolution, material category, pixel-format, and 8-shard balance charts (`17,431` textures)._

   ![Shard 6 Benchmark](notebooks/gta4-upscale-06-shard6/plots/shard_06_benchmark.png)
   _Shard 6 benchmark crops comparing Bicubic 2x, 2xNomosUni SPAN, 2xPublic RealPLKSR-LN (FP32), and 2xAoMR MoSR._

   ![Shard 6 Telemetry](notebooks/gta4-upscale-06-shard6/plots/shard_06_telemetry.png)
   _Shard 6 execution telemetry showing model counts, padding modes, file size distribution, and GPU work-stealing._

   ![Shard 6 Showcase](notebooks/gta4-upscale-06-shard6/plots/shard_06_showcase.png)
   _Shard 6 before-and-after 2x crops across painted metal, tattoo bump normal, vinyl sleeve decal, and door frame wood._

7. **Shard 7 (`gta4-upscale-07-shard7`)**: `17,433/17,433` ok (`11.059 GB`, `41.22 min`, `0.738 MPix/s`). Benchmark: `Bicubic 2x` `42.390 dB` (`0.093` sharpness), `2xNomosUni SPAN` `32.114 dB` (`0.267`), `2xPublic RealPLKSR-LN` `32.782 dB` (`0.986`), `2xAoMR MoSR` `36.690 dB` (`0.609`), `4x-Normal-RG0-BC1` `33.334 dB`.

   ![Shard 7 EDA](notebooks/gta4-upscale-07-shard7/plots/shard_07_eda.png)
   _Shard 7 input resolution, material category, pixel-format, and 8-shard balance charts (`17,433` textures)._

   ![Shard 7 Benchmark](notebooks/gta4-upscale-07-shard7/plots/shard_07_benchmark.png)
   _Shard 7 benchmark crops comparing Bicubic 2x, 2xNomosUni SPAN, 2xPublic RealPLKSR-LN (FP32), and 2xAoMR MoSR._

   ![Shard 7 Telemetry](notebooks/gta4-upscale-07-shard7/plots/shard_07_telemetry.png)
   _Shard 7 execution telemetry showing model distribution, padding counts, output PNG sizes, and GPU work-stealing._

   ![Shard 7 Showcase](notebooks/gta4-upscale-07-shard7/plots/shard_07_showcase.png)
   _Shard 7 before-and-after 2x crops across tile trim, leather normal, transparent window shade, and metal freezer normal._

8. **Shard 8 (`gta4-upscale-08-shard8`)**: `17,432/17,432` ok (`11.045 GB`, `42.02 min`, `0.724 MPix/s`). Benchmark: `Bicubic 2x` `43.500 dB` (`0.094` sharpness), `2xNomosUni SPAN` `35.164 dB` (`0.275`), `2xPublic RealPLKSR-LN` `33.150 dB` (`5.946`), `2xAoMR MoSR` `37.280 dB` (`0.977`), `4x-Normal-RG0-BC1` `35.514 dB`.

   ![Shard 8 EDA](notebooks/gta4-upscale-08-shard8/plots/shard_08_eda.png)
   _Shard 8 input resolution, material category, pixel-format, and 8-shard balance charts (`17,432` textures)._

   ![Shard 8 Benchmark](notebooks/gta4-upscale-08-shard8/plots/shard_08_benchmark.png)
   _Shard 8 benchmark crops comparing Bicubic 2x, 2xNomosUni SPAN, 2xPublic RealPLKSR-LN (FP32), and 2xAoMR MoSR._

   ![Shard 8 Telemetry](notebooks/gta4-upscale-08-shard8/plots/shard_08_telemetry.png)
   _Shard 8 execution telemetry showing model counts, padding breakdown, PNG size distribution, and GPU load balance._

   ![Shard 8 Showcase](notebooks/gta4-upscale-08-shard8/plots/shard_08_showcase.png)
   _Shard 8 before-and-after 2x crops across black marble, stone relief normal, woven rug alpha cutout, and kitchen tray._

## Testing

Run static checks, formatting verification, unit tests, and notebook AST validation locally from the repository root:

```powershell
.venv/Scripts/python -m ruff check scripts/ tests/
.venv/Scripts/python -m black --check scripts/ tests/
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python .agent-local/scripts/check_generated_notebooks.py
```

Notebooks are never executed locally. They are verified on Kaggle GPU T4 x2.

## Metrics

Verified from `extracted-textures/summary.json`, `.agent-local/output/all_shard_metrics.json`, `dds-textures/summary.json`, `.agent-local/logs/install_textures.log`, and OpenRAGE verification on `D:\Games\Grand Theft Auto IV`:

| Metric                              | Value                                                                             | Source                                          |
| ----------------------------------- | --------------------------------------------------------------------------------- | ----------------------------------------------- |
| Archives / loose `.wtd` extracted   | `309` archives, `214` loose `.wtd` (`15,335` populated containers)                | `extracted-textures/summary.json`               |
| Total extracted textures            | `139,451` (`14,602.7` in-MPix, `17.75 GB` PNGs, `0` errors in `6.15s`)            | `extracted-textures/summary.json`               |
| Format breakdown                    | `127,181` `BC1`, `12,036` `BC3`, `149` `BGRA`, `65` `BC2`, `18` `B8G8R8A8`, `2` `L8` | `extracted-textures/summary.json`            |
| Post-fix 8-shard Kaggle upscaling   | `139,451/139,451` ok (`58,410.8` MPix at 2x, `88.502 GB` PNGs, `328.61 min`, `0` errors) | `.agent-local/output/all_shard_metrics.json` |
| D3D9 DDS conversion (`texconv.exe`) | `139,451/139,451` DDS files (`40.855 GB`, `0` errors in `3,110.43s`)              | `dds-textures/summary.json`                     |
| Live GTA IV `update/` installation  | `430` targets, `15,270` containers, `139,286` active textures (`0` errors, `1,098.47s`) | `.agent-local/logs/install_textures.log`   |
| Command-line flags added            | `-nomemrestrict`, `-norestrictions`                                               | `Grand Theft Auto IV/commandline.txt`           |
| OpenRAGE `verify update` (archives)        | `227` archives, `1,234` files, `34,864` resources, `48.8G` decoded, `0` errors (`77.5s`) | `openrage.exe verify update` |
| OpenRAGE `verify --textures update`      | `16,422` dictionaries (`10,010` in models), `136,674` textures decoded, `0` errors (`199.0s`) | `openrage.exe verify --textures update` |
| OpenRAGE `verify --models update/pc`     | `20,527` model files, `34,461` drawables, `131,258` meshes, `0` errors (`47.9s`) | `openrage.exe verify --models update/pc` |

## Troubleshooting

| Problem | Likely Cause | Diagnostic Command | Resolution |
| --- | --- | --- | --- |
| `GTA IV FATAL ERROR: RC20` on launch | Installed overrides built before the `IMG3` `0x2000` resource flag and `RSC5` chunk-shift fix, or stale `update/` archives | `.venv/Scripts/python -m unittest discover -s tests -v` | Uninstall with `install_textures.py --game "<gta4-dir>" --uninstall`, then reinstall with current `scripts/install_textures.py` |
| Installer exits citing missing `dds-textures/assets/` | Upscaled PNG shards or `convert_to_dds.py` outputs have not been placed under `dds-textures/assets/` | `.venv/Scripts/python scripts/convert_to_dds.py --help` | Run all eight Kaggle shards, merge `upscaled-textures/assets/`, and run `convert_to_dds.py` before installing |
| `openrage` skips loose `.wtd`, `.wdr` textures, or fails `--game` lookup | `openrage` requires `GTAIV.exe` in `--game` and does not inspect loose `.wtd` or `.wdr` via archive-only commands | `.venv/Scripts/python scripts/extract_all_textures.py --help` | Use `scripts/extract_all_textures.py --game "<gta4-dir>"`, which handles loose `.wtd` via `extract` and embedded `.wdr` via `textures` |

## Known Limitations

- **In-game web pages (`.whm`)**: OpenRAGE does not extract images embedded inside `.whm` files (`pc/html/`). See [RESEARCH.md](RESEARCH.md#gta-iv-texture-extraction-and-upscaled-replacement-toolchain-2026-12-07) for alternative tools.
- **32-bit process memory ceiling**: GTA IV is a 32-bit executable (`LargeAddressAware=True` on `1.2.0.59`), so the installer automatically adds `-nomemrestrict` and `-norestrictions` to `commandline.txt`.
- **Pre-existing FusionFix model entries**: `openrage verify --models` flags `473` pre-existing `pointer 0x0 is not a valid resource address` entries inside FusionFix's own `*.FusionFix.img` and `update/TBoGT`/`TLAD` `playerped.rpf` files (verified identically against `.gta4-hd-textures-backup/`), with `0` errors introduced across all `20,527` patched `update/pc/` models.

## Documentation

| File                       | Answers                                                                                         |
| -------------------------- | ----------------------------------------------------------------------------------------------- |
| [AGENTS.md](AGENTS.md)     | What must an agent know in every task here?                                                     |
| [RESEARCH.md](RESEARCH.md) | What extraction tools, 2x upscaling models, DDS pipeline, and installer design were chosen?      |
