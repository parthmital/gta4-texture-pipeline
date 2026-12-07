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

All eight notebooks (`notebooks/gta4-upscale-01-shard1.ipynb` through `notebooks/gta4-upscale-08-shard8.ipynb`) currently have `23` cells and **0 saved outputs** (`upscaled-textures/assets/` is empty locally because the completed shard outputs were not downloaded after the Cell 22 zip failure on Kaggle).

Each notebook runs the same 11-section pipeline on its deterministic LPT shard of `manifest.csv`:

| Cells | Section                                   | Purpose and key parameters                                                                                                                                                                | Saved outputs produced when run on Kaggle                                               |
| ----- | ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| 0     | Overview                                  | States shard goal, 8-shard LPT split rationale (`~10.6 to 11.2 GB` `outputs.zip`), model routing, and required Kaggle settings (`GPU T4 x2`, `Internet On`).                              | Markdown only                                                                           |
| 1-2   | 1. Setup and Hardware Check               | Probes `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` support, defines `log`/`heartbeat`/`progress`/`guard`, installs `spandrel==0.4.2`, asserts `2` GPUs and `>= 12.0 GB` free disk. | `logs/notebook.log`, `logs/stacks.log`                                                  |
| 3-4   | 2. Configuration and Budget               | Sets `SHARD_INDEX` (`0..7`), `BUDGET_SEC=38880` (`10.8 h`), `TILE_SIZE=544`, `NORMAL_TILE_SIZE=288`, `TILE_OVERLAP=24`, `SEAM_PAD=16`, `PNG_COMPRESSION=4`.                               | None                                                                                    |
| 5-6   | 3. Data Discovery and LPT Sharding        | Locates `/kaggle/input/` dataset via shallow BFS (skipping `assets/`), assigns textures across 8 shards by pixel area, verifies PNGs in parallel.                                         | `metrics/shard_XX_input_manifest.csv`                                                   |
| 7-8   | 4. Exploratory Data Analysis              | Computes shard resolution, category, pixel-format, and 8-shard load balance charts.                                                                                                       | `plots/shard_XX_eda.png`                                                                |
| 9-10  | 5. Model Download and Verification        | Downloads the 4 checkpoints from [RESEARCH.md](RESEARCH.md#2x-ai-texture-upscaling-stack-for-kaggle-gpu-t4-x2-2026-12-07) with retries and checks `supports_half`.                        | `weights/*.pth`, `weights/*.safetensors`                                                |
| 11-12 | 6. Quality Benchmark and Ablation         | Evaluates `Bicubic 2x`, `alpha_2x`, `ui_2x`, `game_2x`, and `normal_4x` (round-trip `0.5x` PSNR, sharpness ratio, 8px block ratio, normal unit length).                                   | `metrics/shard_XX_benchmark.json`, `plots/shard_XX_benchmark.png`                       |
| 13-14 | 7. VRAM Batch Probe and Timing Plan       | Probes max batch sizes for `game_2x` (`96` to `544`) and `normal_4x` (`n96` to `n288`) at `<= 85%` T4 VRAM, plus a stratified 64-texture batched timing pilot.                            | Console/log timing projection                                                           |
| 15-16 | 8. Dual-GPU Worker Module                 | Writes `/kaggle/working/src/upscale_worker.py` (`%%writefile`) for overlapped decode/GPU/save inference, batched tiling, bleed dilation, wrap/reflect padding.                            | `src/upscale_worker.py`                                                                 |
| 17-18 | 9. Parallel T4 x2 Execution and Watchdog  | Splits shard by weighted GPU cost (`4.5x` normals, `1.35x` alpha) across `gpu0` and `gpu1`, relays logs, checks both logs on exit/stall, merges worker CSVs.                              | `upscaled-textures/manifest_shard_XX.csv`, `metrics/shard_XX_summary.json`, worker logs |
| 19-20 | 10. Output Verification and Visualisation | Audits all upscaled PNG headers (`2x` dimensions), checks up to 50 normals and 50 alpha masks, plots telemetry and checkerboard-composited before/after crops.                            | `metrics/shard_XX_verification.json`, `plots/shard_XX_telemetry.png`, `_showcase.png`   |
| 21-22 | 11. Final Output Archive and Download     | Removes `weights/` and `src/`, streams `upscaled-textures/assets/` into `outputs.zip` (unlinking raw PNGs after flushing), verifies entry count, keeps `<30` files.                       | `metrics/shard_XX_failures.json`, `outputs.zip`                                         |

Deterministic LPT shard assignments verified against `extracted-textures/manifest.csv`, plus observed metrics from the initial Shard 1 and Shard 2 Kaggle runs before the pipeline fixes (where Cell 22 failed due to disk doubling):

| Notebook                                 | Textures | Input MPix | Output MPix (2x) | Observed pre-fix Kaggle metrics (`2026-12-07`)                                                                                                            |
| ---------------------------------------- | -------- | ---------- | ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `notebooks/gta4-upscale-01-shard1.ipynb` | 17,432   | 1,825.34   | 7,301.35         | `17,432/17,432` upscaled (`0` errors, `1.0004` median normal len), `10.635 GB` PNGs, `0.366 MPix/s` (`83.22 min` GPU stage, failed at Cell 22 disk check) |
| `notebooks/gta4-upscale-02-shard2.ipynb` | 17,430   | 1,825.34   | 7,301.35         | `17,430/17,430` upscaled (`0` errors, `1.0004` median normal len), `10.635 GB` PNGs, `0.325 MPix/s` (`93.62 min` GPU stage, failed at Cell 22 disk check) |
| `notebooks/gta4-upscale-03-shard3.ipynb` | 17,430   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                    |
| `notebooks/gta4-upscale-04-shard4.ipynb` | 17,432   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                    |
| `notebooks/gta4-upscale-05-shard5.ipynb` | 17,431   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                    |
| `notebooks/gta4-upscale-06-shard6.ipynb` | 17,431   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                    |
| `notebooks/gta4-upscale-07-shard7.ipynb` | 17,433   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                    |
| `notebooks/gta4-upscale-08-shard8.ipynb` | 17,432   | 1,825.34   | 7,301.35         | Not yet run on Kaggle.                                                                                                                                    |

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

| Metric                             | Value                                                                    | Source                                    |
| ---------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------- |
| Archives scanned                   | 309                                                                      | `extracted-textures/summary.json`         |
| Loose `.wtd` files scanned         | 214                                                                      | `extracted-textures/summary.json`         |
| Archived `.wtd` containers scanned | 6,452                                                                    | `extracted-textures/summary.json`         |
| Archived `.wdr` containers scanned | 22,903                                                                   | `extracted-textures/summary.json`         |
| Containers containing textures     | 15,335                                                                   | `extracted-textures/summary.json`         |
| Total textures extracted           | 139,451                                                                  | `extracted-textures/summary.json`         |
| Archived `.wtd` textures           | 70,909                                                                   | `extracted-textures/summary.json`         |
| Archived `.wdr` textures           | 65,845                                                                   | `extracted-textures/summary.json`         |
| Loose `.wtd` textures              | 2,697                                                                    | `extracted-textures/summary.json`         |
| Total input megapixels             | 14,602.7 MPix (`58,410.8` MPix at 2x)                                    | `extracted-textures/manifest.csv`         |
| Format breakdown                   | 127,181 `BC1`, 12,036 `BC3`, 149 `BGRA`, 65 `BC2`, 18 `B8G8R8A8`, 2 `L8` | `extracted-textures/summary.json`         |
| Missing or empty PNGs              | 0                                                                        | Disk scan of `extracted-textures/assets/` |
| Total PNG size on disk             | 17.75 GB (`16.53 GiB`, `17,746,375,893` bytes)                           | Disk scan of `extracted-textures/assets/` |
| Total dataset folder size on disk  | 17.77 GB (`16.55 GiB`, `17,771,476,715` bytes)                           | Disk scan of `extracted-textures/`        |
| Extraction duration and errors     | `6.15` seconds, `0` errors, `0` warnings                                 | `extracted-textures/summary.json`         |
| Upscaled runtime and PSNR metrics  | Not measured in the current repository.                                  | `upscaled-textures/` (empty)              |

## Known Limitations

- **In-game web pages (`.whm`)**: OpenRAGE does not extract images embedded inside `.whm` files (`pc/html/`). See [RESEARCH.md](RESEARCH.md#gta-iv-texture-extraction-and-upscaled-replacement-toolchain-2026-12-07) for alternative tools.
- **Re-injection scripts not yet implemented**: Converting upscaled PNGs back to compatible DDS formats (`BC1`, `BC2`, `BC3`, 32-bit `BGRA`, not `BC7`) and packing them into FusionFix `update/` is not yet scripted in `scripts/`. Engine constraints and `.wdr` page limits are documented in [AGENTS.md](AGENTS.md#gotchas) and [RESEARCH.md](RESEARCH.md#gta-iv-texture-extraction-and-upscaled-replacement-toolchain-2026-12-07).
- **32-bit process memory ceiling**: GTA IV is a 32-bit process, so upscaled texture packs require `-nomemrestrict` and `-norestrictions` active and moderate scale factors to prevent streaming drop-out.

## Documentation

| File                       | Answers                                                                                 |
| -------------------------- | --------------------------------------------------------------------------------------- |
| [AGENTS.md](AGENTS.md)     | What must an agent know in every task here?                                             |
| [RESEARCH.md](RESEARCH.md) | What extraction tools and 2x upscaling models were evaluated, and why were they chosen? |
