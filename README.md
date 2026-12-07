# GTA IV Texture Pipeline

A repo-local extraction and replacement workspace for Grand Theft Auto IV: The Complete Edition textures, built around OpenRAGE and FusionFix's non-destructive `update` override folder.

## Table of Contents

- [Quick Start](#quick-start)
- [Tech Stack](#tech-stack)
- [Structure](#structure)
- [Scripts](#scripts)
- [Metrics](#metrics)
- [Known Limitations](#known-limitations)
- [Documentation](#documentation)

## Quick Start

1. Download and unpack `openrage-v0.8.0-windows-x86_64.zip` into `.agent-local/tools/openrage/openrage-v0.8.0-windows-x86_64/` (verified SHA256 `e02b2d1cba56f36d3cbfbba10378d50c37757dcdf926380ad58faf1cf62a0d92`).
2. Run the full extraction from the repository root (`D:\Games\gta4-texture-pipeline`):

   ```powershell
   python scripts/extract_all_textures.py --game "D:\Games\Grand Theft Auto IV"
   ```

   Expected result: extracts all `.wtd` and embedded `.wdr` textures as PNG files under `extracted-textures/assets/`, preserving `<archive_vpath>/<container.ext>/<texture_name>.png`, and writes `extracted-textures/manifest.csv`, `extracted-textures/summary.json`, and `extracted-textures/errors.csv`.

3. Upscale the PNG files from `extracted-textures/assets/` into `upscaled-textures/assets/`, keeping the exact same relative folder and file names (for example `upscaled-textures/assets/pc/models/cdimages/vehicles.img/admiral.wtd/admiral_badges.png`).
4. Keep normal maps (`*_n`, `*_normal`) and specular maps (`*_s`, `*_spec`) separated from naive colour upscaling when running your upscaler, and keep output dimensions as powers of two.

## Tech Stack

| Component            | Version               | Purpose                                                          | Where used                        |
| -------------------- | --------------------- | ---------------------------------------------------------------- | --------------------------------- |
| Python               | 3.13.18               | Parallel orchestration and manifest generation                   | `scripts/extract_all_textures.py` |
| OpenRAGE             | v0.8.0                | IMG3/RPF2/RPF3 archive reader and `.wtd`/`.wdr` texture exporter | `.agent-local/tools/openrage/`    |
| FusionFix OverLoader | Installed in game dir | Loads `.img`, `.rpf`, and loose `.wtd` overrides from `update/`  | `Grand Theft Auto IV/update/`     |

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
  extracted-textures/
    assets/
    errors.csv
    manifest.csv
    summary.json
  scripts/
    extract_all_textures.py
  upscaled-textures/
    assets/
  .gitignore
  AGENTS.md
  README.md
  RESEARCH.md
```

Tracked files live at the root and in `scripts/`. Tool binaries, logs, caches, extracted PNGs, and upscaled PNGs are ignored in `.gitignore`.

## Scripts

- `scripts/extract_all_textures.py`: Enumerates all `.img`, `.rpf`, and loose `.wtd` files in a GTA IV installation, extracts `.wtd` and embedded `.wdr` textures to PNG via OpenRAGE (with automatic RSC5 safe-name sanitization for FusionFix `memory:$...:` texture names), and records dimensions, pixel formats, and mip counts in `manifest.csv`.

## Metrics

Verified from `extracted-textures/summary.json`, `extracted-textures/manifest.csv`, and disk verification on `2026-12-07`:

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
| Format breakdown                   | 127,181 `BC1`, 12,036 `BC3`, 149 `BGRA`, 65 `BC2`, 18 `B8G8R8A8`, 2 `L8` | `extracted-textures/summary.json`         |
| Missing or empty PNGs              | 0                                                                        | Manifest disk check                       |
| Total PNG size on disk             | 16.53 GB                                                                 | Disk scan of `extracted-textures/assets/` |
| Errors and warnings                | 0 errors, 0 warnings                                                     | `extracted-textures/summary.json`         |

## Known Limitations

- **In-game web pages (`.whm`)**: OpenRAGE does not extract images embedded inside the 726 loose `.whm` files (`pc/html/`). Use `reditec/SparkIV` if you also want to upscale in-game browser textures.
- **Pixel format compatibility**: GTA IV supports only `BC1` (DXT1), `BC2` (DXT3), `BC3` (DXT5), and 32-bit `BGRA` DDS formats (not `BC7`).
- **Embedded `.wdr` size limits**: When replacing textures inside `.wdr` models later, OpenRAGE notes that a `.wdr` can only grow by pages no larger than its smallest page, so oversized upscales inside `.wdr` files may need smaller scale factors.
- **32-bit memory ceiling**: GTA IV is a 32-bit process. Keep `-nomemrestrict` and `-norestrictions` active and moderate upscale factors to prevent streaming drop-out or out-of-memory crashes.

## Documentation

| File          | Answers                                                                            |
| ------------- | ---------------------------------------------------------------------------------- |
| `AGENTS.md`   | What must an agent know in every task here?                                        |
| `RESEARCH.md` | What extraction and replacement tools were evaluated, and why was OpenRAGE chosen? |
