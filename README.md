# GTA IV Texture Pipeline

A repo-local texture extraction and 2x AI upscaling pipeline for Grand Theft Auto IV: The Complete Edition, built for modders using OpenRAGE, Kaggle GPU T4 x2 notebooks, and FusionFix `update/` overrides.

## Table of Contents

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
- [Known Limitations](#known-limitations)
- [Documentation](#documentation)

## Quick Start

1. Download `openrage-v0.8.0-windows-x86_64.zip` (SHA256 `e02b2d1cba56f36d3cbfbba10378d50c37757dcdf926380ad58faf1cf62a0d92`, recorded in `.agent-local/downloads/SHA256SUMS.txt`) and unpack it into `.agent-local/tools/openrage/openrage-v0.8.0-windows-x86_64/`.
2. Run the full extraction from the repository root:

   ```powershell
   .venv/Scripts/python scripts/extract_all_textures.py --game "D:\Games\Grand Theft Auto IV"
   ```

   Expected result: extracts all `.wtd` and embedded `.wdr` textures as PNG files under `extracted-textures/assets/<container_vpath>/<texture_name>.png`, and writes `extracted-textures/manifest.csv`, `extracted-textures/summary.json`, `extracted-textures/errors.csv`, and `.agent-local/logs/extract_all_textures.log`.

3. Package `extracted-textures/` (`assets/` and `manifest.csv`, `17.77 GB` / `16.55 GiB`) and upload it as a Kaggle Dataset.
4. Run all eight shard notebooks (`notebooks/gta4-upscale-01-shard1.ipynb` through `notebooks/gta4-upscale-08-shard8.ipynb`) on Kaggle with **GPU T4 x2** and **Internet On**, then unpack each shard's `outputs.zip` into `upscaled-textures/`.
5. Regenerate all eight notebooks from the repository root after editing the generator:

   ```powershell
   .venv/Scripts/python scripts/build_kaggle_notebooks.py
   ```

   Expected result: writes 8 validated `nbformat` 4.5 notebooks (`23` cells each) under `notebooks/`.

## Tech Stack

| Component            | Version               | Purpose                                                             | Where used                     |
| -------------------- | --------------------- | ------------------------------------------------------------------- | ------------------------------ |
| Python               | 3.13.18               | Local extraction orchestration, manifest writing, notebook building | `.venv/`, `scripts/`           |
| OpenRAGE             | v0.8.0                | IMG3/RPF2/RPF3 archive reader and `.wtd`/`.wdr` texture exporter    | `.agent-local/tools/openrage/` |
| `nbformat`           | 5.11.1                | Notebook serialization and schema v4.5 validation                   | `.venv/`, `scripts/`           |
| `ruff`               | 0.17.6                | Python static lint checks                                           | `.venv/`                       |
| `black`              | 26.12.0               | Python code formatting checks                                       | `.venv/`                       |
| `spandrel` + PyTorch | `spandrel==0.4.2`     | FP16 super-resolution inference on Kaggle GPU T4 x2                 | `notebooks/`                   |
| FusionFix OverLoader | Installed in game dir | Target override loader for future `update/` deployment              | `Grand Theft Auto IV/update/`  |

## Structure

```text
gta4-texture-pipeline/
  .agent-local/
    downloads/
    logs/
    scripts/
    tmp/
    tools/
  .cache/
  .venv/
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
    extract_all_textures.py
  upscaled-textures/
    assets/
  .gitignore
  AGENTS.md
  README.md
  RESEARCH.md
```

- `scripts/` and `notebooks/` hold tracked source code and generated Kaggle notebooks.
- `.venv/`, `.agent-local/`, `.cache/`, `extracted-textures/`, `upscaled-textures/`, and `*.zip` (including `extracted-textures.zip`) are ignored in `.gitignore`.

## Prerequisites

- Windows 11 with Grand Theft Auto IV: The Complete Edition installed.
- Python 3.13 installed on the host.
- OpenRAGE `v0.8.0` unpacked at `.agent-local/tools/openrage/openrage-v0.8.0-windows-x86_64/openrage.exe`.
- A Kaggle account with GPU T4 x2 access and Internet enabled for running the upscaling notebooks.

## Installation

System Python only includes `pip`, so local scripts and checks must run through `.venv/`:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install nbformat ruff black
```

## Environment Variables

| Name                      | Required | Purpose                                                                 | Format                   | Example                        | Default             | Security notes            |
| ------------------------- | -------- | ----------------------------------------------------------------------- | ------------------------ | ------------------------------ | ------------------- | ------------------------- |
| `GTA4_GAME_DIR`           | Optional | Path to the Grand Theft Auto IV folder when `--game` is omitted         | Windows filesystem path  | `D:\Games\Grand Theft Auto IV` | Empty string (`""`) | Local path only           |
| `PYTORCH_CUDA_ALLOC_CONF` | Optional | Enables expandable CUDA segments inside Kaggle notebooks when supported | PyTorch allocator config | `expandable_segments:True`     | Probed at startup   | Set automatically in code |
| `CUDA_VISIBLE_DEVICES`    | Optional | Pins `gpu0` and `gpu1` worker subprocesses to separate T4 GPUs          | GPU index (`0` or `1`)   | `0`                            | Host default        | Set automatically in code |

## Scripts

- `scripts/extract_all_textures.py`: Scans all `.img`, `.rpf`, and loose `.wtd` files under `--game` (or `GTA4_GAME_DIR`), exports `.wtd` and embedded `.wdr` textures to PNG via OpenRAGE (sanitizing FusionFix `memory:$...:` RSC5 names when needed), and writes `manifest.csv`, `summary.json`, and `errors.csv`. Supports `--openrage`, `--out`, `--workers` (default `16`), `--limit` (default `0`), and `--containers` for partial re-extraction.
- `scripts/build_kaggle_notebooks.py`: Generates all eight deterministic LPT-sharded Kaggle notebooks under `--out-dir` (default `notebooks/`) using `nbformat` 4.5 with LF line endings and preserved cell IDs.

## Notebooks

All eight notebooks (`notebooks/gta4-upscale-01-shard1.ipynb` through `notebooks/gta4-upscale-08-shard8.ipynb`) contain `23` cells and cleared outputs ready to run on Kaggle GPU T4 x2. Downloaded pre-optimization Kaggle run artifacts from Shard 1 and Shard 2 (`2026-12-07`, `outputs.zip` unpacked) reside locally under `notebooks/gta4-upscale-01-shard1/` and `notebooks/gta4-upscale-02-shard2/` (ignored by Git).

Each updated notebook runs the same 11-section pipeline on its deterministic LPT shard of `manifest.csv`:

| Cells | Section                                   | Purpose and key parameters                                                                                                                                                                | Saved outputs produced when run on Kaggle                                               |
| ----- | ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| 0     | Overview                                  | States shard goal, 8-shard LPT split rationale (`~10.9 GB` `outputs.zip`), model routing, and required Kaggle settings (`GPU T4 x2`, `Internet On`).                                      | Markdown only                                                                           |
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

### Downloaded Kaggle Output Walkthrough (Shard 1 and Shard 2, Pre-Optimization Run)

Shard 1 (`notebooks/gta4-upscale-01-shard1/__notebook__.ipynb`) and Shard 2 (`notebooks/gta4-upscale-02-shard2/__notebook__.ipynb`) ran to completion on Kaggle (`Python 3.13.16`, `PyTorch 2.11.0+cu130`, `CUDA 13.0`, `2 x Tesla T4 15.64 GB`, `4` CPUs, `32.9 GB` RAM, `20.94 GB` free disk) before the `2026-12-08` fixes:

1. **Shard 1 (`gta4-upscale-01-shard1`)**:
   - **Cells 1-8 (Setup, Sharding, EDA)**: Verified `17,432` input PNGs (`1,825.34` in-MPix, `7,301.35` out-MPix, `2.214 GB`, `15,856` `BC1`, `1,547` `BC3`, `17` `BGRA`, `9` `BC2`, `3` `B8G8R8A8`).
   - **Cells 9-14 (Models, Benchmark, VRAM Probe)**: Confirmed `supports_half=True` for all 4 checkpoints. Benchmark round-trip PSNR: `Bicubic 2x` `44.381 dB` (`0.092` sharpness), `2xNomosUni SPAN` `34.031 dB` (`0.255`), `2xPublic RealPLKSR-LN` `36.041 dB` (`1.018`), `2xAoMR MoSR` `38.956 dB` (`1.068`), `4x-Normal-RG0-BC1` `33.658 dB` (`1.0` median normal unit length). Probed batch sizes capped at `{'96': 64, '160': 48, '288': 24, '352': 12, '544': 6, 'n96': 16, 'n160': 8, 'n288': 4}`.
   - **Cells 15-22 (Workers, Verification, Archive)**: Upscaled `17,432/17,432` textures (`0` errors) in `44.75 min` (`0.68 MPix/s` combined, `6.13 GB` peak VRAM). Output CSV (`upscaled-textures/manifest_shard_01.csv`, `17,432` rows, columns `output_relpath`, `in_width`, `in_height`, `out_width`, `out_height`, `pixel_format`, `model_used`, `is_normal`, `has_alpha`, `pad_mode`, `out_bytes`, `status`) totals `10.897 GB`. Header audit: `17,432/17,432` passed, `50/50` alpha 4-channel preserved, `1.0004` median normal unit length. `outputs.zip` (`17,454` files, `10.91 GB`) finished in `0.8 min` leaving `10.02 GB` free and `23` files.

![Shard 1 EDA](notebooks/gta4-upscale-01-shard1/plots/shard_01_eda.png)
_Shard 1 input resolution, category, pixel-format, and global 8-shard load balance charts (`17,432` textures)._

![Shard 1 Benchmark](notebooks/gta4-upscale-01-shard1/plots/shard_01_benchmark.png)
_Shard 1 quality benchmark crops comparing Bicubic 2x, 2xNomosUni SPAN, 2xPublic RealPLKSR-LN, and 2xAoMR MoSR._

![Shard 1 Telemetry](notebooks/gta4-upscale-01-shard1/plots/shard_01_telemetry.png)
_Shard 1 execution telemetry showing model counts, wrap vs reflect counts, and 2x PNG output sizes._

![Shard 1 Showcase](notebooks/gta4-upscale-01-shard1/plots/shard_01_showcase.png)
_Shard 1 before-and-after 2x crops (note the pre-fix 1x checkerboard scale mismatch in the alpha row)._

2. **Shard 2 (`gta4-upscale-02-shard2`)**:
   - **Cells 1-8 (Setup, Sharding, EDA)**: Verified `17,430` input PNGs (`1,825.34` in-MPix, `7,301.35` out-MPix, `2.215 GB`, `15,936` `BC1`, `1,466` `BC3`, `18` `BGRA`, `7` `BC2`, `2` `L8`, `1` `B8G8R8A8`).
   - **Cells 9-14 (Models, Benchmark, VRAM Probe)**: Benchmark round-trip PSNR: `Bicubic 2x` `43.278 dB` (`0.089` sharpness), `2xNomosUni SPAN` `33.642 dB` (`0.237`), `2xPublic RealPLKSR-LN` `34.937 dB` (`0.658`), `2xAoMR MoSR` `37.467 dB` (`0.734`), `4x-Normal-RG0-BC1` `34.993 dB` (`1.0` median normal unit length).
   - **Cells 15-22 (Workers, Verification, Archive)**: Upscaled `17,430/17,430` textures (`0` errors) in `48.78 min` (`0.624 MPix/s` combined, `6.13 GB` peak VRAM, `gpu0` finished in `43.2 min` while `gpu1` took `48.7 min`). Output CSV (`upscaled-textures/manifest_shard_02.csv`, `17,430` rows) totals `10.895 GB`. Header audit: `17,430/17,430` passed, `50/50` alpha preserved, `1.0004` median normal unit length. `outputs.zip` (`17,452` files, `10.90 GB`) finished in `0.8 min` leaving `10.02 GB` free and `23` files.

![Shard 2 EDA](notebooks/gta4-upscale-02-shard2/plots/shard_02_eda.png)
_Shard 2 input resolution, category, pixel-format, and global 8-shard load balance charts (`17,430` textures)._

![Shard 2 Benchmark](notebooks/gta4-upscale-02-shard2/plots/shard_02_benchmark.png)
_Shard 2 quality benchmark crops comparing Bicubic 2x, 2xNomosUni SPAN, 2xPublic RealPLKSR-LN, and 2xAoMR MoSR._

![Shard 2 Telemetry](notebooks/gta4-upscale-02-shard2/plots/shard_02_telemetry.png)
_Shard 2 execution telemetry showing model counts, wrap vs reflect counts, and 2x PNG output sizes._

![Shard 2 Showcase](notebooks/gta4-upscale-02-shard2/plots/shard_02_showcase.png)
_Shard 2 before-and-after 2x crops from the pre-fix Kaggle run._

### Issues Found in Shard 1 and Shard 2 Outputs and Fixes Applied (`2026-12-08`)

- **32x32 `B8G8R8A8` corruption (`4.98 dB` PSNR)**: `2xPublic_realplksr_dysample_layernorm_real` corrupted synthetic green-magenta checkerboards under FP16 `autocast` + `channels_last` and received non-UI 3D assets (`cutsprops.img`, `componentpeds.img`, `plantsmgr.wtd`). Fixed by restricting `ui_2x` to UI/HUD/frontend containers in FP32 contiguous `NCHW` and upscaling synthetic debug checkerboards with `INTER_NEAREST`.
- **Rejected swizzled `BC3` normal maps (`26` per shard, `212` across all shards)**: `DXT5_NM_0G0A` (`R=0, B=0, G=ny, A=nx`), `RG0+Alpha` decal normals, and steep `BC1` normals (`B_med` between `145` and `179`) previously routed to `game_2x` + `alpha_2x`. Fixed by implementing layout-aware detection (`rgb_tangent`, `dxt5_nm_0g0a`, `rg0_alpha`) and routing all three through `4x-Normal-RG0-BC1` + FP32 tangent renormalization.
- **Alpha fringe halos, `L8` RGB expansion, and 1-axis tile seams**: Updated `bleed_rgb_into_transparent` to seed from `alpha >= 64` (preserving `alpha > 0` pixels), preserved `L8` grayscale single-channel PNG output, added independent per-axis wrap/reflect padding synchronized across RGB and Alpha, and switched `run_tiled` feathering to raised-cosine windows.
- **Underutilized T4 VRAM (`6.13 GB / 15.64 GB`, `39%`) and `5.5 min` GPU imbalance**: Raised probe ceilings across pixel-area buckets (including `544x544` untiled normals when VRAM permits), replaced static GPU splits with `fcntl.flock` dynamic work-stealing, switched to native `.half()` weights + pinned async H2D + batched D2H transfers, merged `BC1`/`BC2`/`BC3`/`L8` buckets, capped OpenCV/PyTorch worker threads at `1` to stop 4-vCPU oversubscription, and moved `logs/` last into `outputs.zip`.

| Notebook                                 | Textures | Input MPix | Output MPix (2x) | Observed pre-fix Kaggle metrics (`2026-12-07`)                                                                                                                      |
| ---------------------------------------- | -------- | ---------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `notebooks/gta4-upscale-01-shard1.ipynb` | 17,432   | 1,825.34   | 7,301.35         | `17,432/17,432` upscaled (`0` errors, `1.0004` median normal len), `10.897 GB` PNGs (`10.91 GB` zip), `0.68 MPix/s` (`44.75 min` GPU stage), re-run pending fixes.  |
| `notebooks/gta4-upscale-02-shard2.ipynb` | 17,430   | 1,825.34   | 7,301.35         | `17,430/17,430` upscaled (`0` errors, `1.0004` median normal len), `10.895 GB` PNGs (`10.90 GB` zip), `0.624 MPix/s` (`48.78 min` GPU stage), re-run pending fixes. |
| `notebooks/gta4-upscale-03-shard3.ipynb` | 17,430   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                              |
| `notebooks/gta4-upscale-04-shard4.ipynb` | 17,432   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                              |
| `notebooks/gta4-upscale-05-shard5.ipynb` | 17,431   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                              |
| `notebooks/gta4-upscale-06-shard6.ipynb` | 17,431   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                              |
| `notebooks/gta4-upscale-07-shard7.ipynb` | 17,433   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                              |
| `notebooks/gta4-upscale-08-shard8.ipynb` | 17,432   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                              |

## Testing

Run static checks, formatting verification, and notebook AST validation locally from the repository root:

```powershell
.venv/Scripts/python -m ruff check scripts/
.venv/Scripts/python -m black --check scripts/
.venv/Scripts/python .agent-local/scripts/check_generated_notebooks.py
```

Notebooks are never executed locally. They are verified on Kaggle GPU T4 x2.

## Metrics

Verified from `extracted-textures/summary.json`, `extracted-textures/manifest.csv`, `extracted-textures/errors.csv`, and disk inspection on `2026-12-07`:

| Metric                             | Value                                                                    | Source                                      |
| ---------------------------------- | ------------------------------------------------------------------------ | ------------------------------------------- |
| Archives scanned                   | 309                                                                      | `extracted-textures/summary.json`           |
| Loose `.wtd` files scanned         | 214                                                                      | `extracted-textures/summary.json`           |
| Archived `.wtd` containers scanned | 6,452                                                                    | `extracted-textures/summary.json`           |
| Archived `.wdr` containers scanned | 22,903                                                                   | `extracted-textures/summary.json`           |
| Containers containing textures     | 15,335                                                                   | `extracted-textures/summary.json`           |
| Total textures extracted           | 139,451                                                                  | `extracted-textures/summary.json`           |
| Archived `.wtd` textures           | 70,909                                                                   | `extracted-textures/summary.json`           |
| Archived `.wdr` textures           | 65,845                                                                   | `extracted-textures/summary.json`           |
| Loose `.wtd` textures              | 2,697                                                                    | `extracted-textures/summary.json`           |
| Total input megapixels             | 14,602.7 MPix (`58,410.8` MPix at 2x)                                    | `extracted-textures/manifest.csv`           |
| Format breakdown                   | 127,181 `BC1`, 12,036 `BC3`, 149 `BGRA`, 65 `BC2`, 18 `B8G8R8A8`, 2 `L8` | `extracted-textures/summary.json`           |
| Missing or empty PNGs              | 0                                                                        | Disk scan of `extracted-textures/assets/`   |
| Total PNG size on disk             | 17.75 GB (`16.53 GiB`, `17,746,375,893` bytes)                           | Disk scan of `extracted-textures/assets/`   |
| Total dataset folder size on disk  | 17.77 GB (`16.55 GiB`, `17,771,476,715` bytes)                           | Disk scan of `extracted-textures/`          |
| Extraction duration and errors     | `6.15` seconds, `0` errors, `0` warnings                                 | `extracted-textures/summary.json`           |
| Shard 1 pre-fix Kaggle metrics     | `17,432/17,432` ok, `0.68 MPix/s`, `44.75 min`, `10.897 GB` PNGs         | `notebooks/gta4-upscale-01-shard1/metrics/` |
| Shard 2 pre-fix Kaggle metrics     | `17,430/17,430` ok, `0.624 MPix/s`, `48.78 min`, `10.895 GB` PNGs        | `notebooks/gta4-upscale-02-shard2/metrics/` |
| Post-fix 8-shard Kaggle metrics    | Not measured in the current repository.                                  | Pending Kaggle T4 x2 re-run of `notebooks/` |

## Known Limitations

- **In-game web pages (`.whm`)**: OpenRAGE does not extract images embedded inside `.whm` files (`pc/html/`). See [RESEARCH.md](RESEARCH.md#gta-iv-texture-extraction-and-upscaled-replacement-toolchain-2026-12-07) for alternative tools.
- **Re-injection scripts not yet implemented**: Converting upscaled PNGs back to compatible DDS formats (`BC1`, `BC2`, `BC3`, 32-bit `BGRA`, not `BC7`) and packing them into FusionFix `update/` is not yet scripted in `scripts/`. Engine constraints and `.wdr` page limits are documented in [AGENTS.md](AGENTS.md#gotchas) and [RESEARCH.md](RESEARCH.md#gta-iv-texture-extraction-and-upscaled-replacement-toolchain-2026-12-07).
- **32-bit process memory ceiling**: GTA IV is a 32-bit process, so upscaled texture packs require `-nomemrestrict` and `-norestrictions` active and moderate scale factors to prevent streaming drop-out.

## Documentation

| File                       | Answers                                                                                 |
| -------------------------- | --------------------------------------------------------------------------------------- |
| [AGENTS.md](AGENTS.md)     | What must an agent know in every task here?                                             |
| [RESEARCH.md](RESEARCH.md) | What extraction tools and 2x upscaling models were evaluated, and why were they chosen? |
