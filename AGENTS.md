# Agent Guide

Purpose: rules and commands every agent task in this repository needs. Read when: always.
Last verified: 2026-12-08.

## Commands

- Extract all GTA IV textures to PNG and build manifest: `.venv/Scripts/python scripts/extract_all_textures.py --game "<gta4-dir>"`
- Build all eight Kaggle 2x upscaling shard notebooks: `.venv/Scripts/python scripts/build_kaggle_notebooks.py`
- Lint Python scripts: `.venv/Scripts/python -m ruff check scripts/`
- Check formatting on Python scripts: `.venv/Scripts/python -m black --check scripts/`
- Validate generated notebook syntax and formatting: `.venv/Scripts/python .agent-local/scripts/check_generated_notebooks.py`

## Conventions

| Kind                    | Convention             | Example                     | Exceptions                          |
| ----------------------- | ---------------------- | --------------------------- | ----------------------------------- |
| Directories             | kebab-case             | `extracted-textures/`       | `.agent-local/` (harness workspace) |
| Root docs               | UPPERCASE `.md`        | `README.md`, `RESEARCH.md`  | None                                |
| Python scripts          | snake_case, verb first | `extract_all_textures.py`   | None                                |
| Functions and variables | snake_case             | `export_archived_container` | None                                |
| Constants               | UPPER_SNAKE_CASE       | `ARCHIVE_SUFFIXES`          | None                                |
| Classes                 | PascalCase             | `TextureRecord`             | None                                |

- Run Python commands with `.venv/Scripts/python` because system Python lacks `nbformat`, `ruff`, and `black`.
- Keep all tools, caches, downloads, logs, and temporary staging folders inside `.agent-local/` or `.cache/`, never in user profile folders or the game installation directory.
- Keep `extracted-textures/`, `upscaled-textures/`, and `*.zip` ignored in `.gitignore`.
- Every tracked script must accept `--game` or `GTA4_GAME_DIR` rather than hardcoding machine-specific paths.

## Gotchas

- **OpenRAGE `textures` fails on loose `.wtd` files**: `openrage textures` only reads inside archives. Use `openrage extract <loose.wtd> --as png` and `--as dds` for loose `.wtd` files.
- **OpenRAGE `extract --as png` skips embedded `.wdr` textures**: `extract` leaves `.wdr` files raw. Run `openrage textures <archive/file.wdr> --export <dir> --png` on `.wdr` entries to extract embedded textures.
- **Folder collisions between `.wtd` and `.wdr`**: `weapons.img` and other archives contain matching `<name>.wtd` and `<name>.wdr` pairs. Preserve the container extension in the output directory path.
- **GTA IV pixel format limits**: Only DXT1 (`BC1`), DXT3 (`BC2`), DXT5 (`BC3`), and 32-bit `BGRA` DDS textures work in GTA IV. Never convert upscaled replacements to BC7.
- **OpenRAGE cache path**: `openrage keys` writes `gta4.keys` to Windows `FOLDERID_RoamingAppData` (`openrage/gta4.keys`) because Rust ignores `%APPDATA%` overrides on Windows.
- **Swizzled BC3 normals and RealPLKSR FP16 overflow**: `BC3` normal maps include `DXT5_NM` (`R=0, B=0, G=ny, A=nx`) and `RG0+Alpha` decals that fail naive blue-dominance checks, and `RealPLKSR-DySample-LN` (`ui_2x`) overflows/corrupts 32x32 checkerboards in FP16/`channels_last` so it must run in FP32 contiguous `NCHW` on UI paths only.

## Docs

- `README.md`: project overview, setup, commands, notebook walkthrough, and verified extraction metrics.
- `RESEARCH.md`: dated evidence behind extraction toolchain and Kaggle upscaling model choices.
