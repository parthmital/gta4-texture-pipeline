# Agent Guide

Purpose: rules and commands every agent task in this repository needs. Read when: always.
Last verified: 2026-12-09.

## Commands

- Extract all GTA IV textures to PNG and build manifest: `.venv/Scripts/python scripts/extract_all_textures.py --game "<gta4-dir>"`
- Build all eight Kaggle 2x upscaling shard notebooks: `.venv/Scripts/python scripts/build_kaggle_notebooks.py`
- Convert upscaled PNGs to GTA-IV-compatible DDS files: `.venv/Scripts/python scripts/convert_to_dds.py`
- Install upscaled DDS textures into any GTA IV edition (CLI or GUI): `.venv/Scripts/python scripts/install_textures.py --game "<gta4-dir>"` or `.venv/Scripts/python scripts/install_textures.py --gui`
- Uninstall installed textures cleanly: `.venv/Scripts/python scripts/install_textures.py --game "<gta4-dir>" --uninstall`
- Lint Python scripts and tests: `.venv/Scripts/python -m ruff check scripts/ tests/`
- Check formatting on Python scripts and tests: `.venv/Scripts/python -m black --check scripts/ tests/`
- Run unit tests: `.venv/Scripts/python -m unittest discover -s tests -v`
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

- Run Python commands with `.venv/Scripts/python` because system Python lacks `nbformat`, `cryptography`, `ruff`, and `black`.
- Keep all tools, caches, downloads, logs, and temporary staging folders inside `.agent-local/` or `.cache/`, never in user profile folders or the game installation directory.
- Keep `extracted-textures/assets/`, `upscaled-textures/assets/`, `notebooks/*/upscaled-textures/assets/`, `dds-textures/assets/`, and `*.zip` ignored in `.gitignore` while keeping manifests, metrics, plots, logs, and `__notebook__.ipynb` runs tracked.
- Every tracked script must accept `--game` or `GTA4_GAME_DIR` rather than hardcoding machine-specific paths.

## Gotchas

- **OpenRAGE `textures` fails on loose `.wtd` files**: `openrage textures` only reads inside archives. Use `openrage extract <loose.wtd> --as png` and `--as dds` for loose `.wtd` files.
- **OpenRAGE `extract --as png` skips embedded `.wdr` textures**: `extract` leaves `.wdr` files raw. Run `openrage textures <archive/file.wdr> --export <dir> --png` on `.wdr` entries to extract embedded textures.
- **Folder collisions between `.wtd` and `.wdr`**: `weapons.img` and other archives contain matching `<name>.wtd` and `<name>.wdr` pairs. Preserve the container extension in the output directory path.
- **GTA IV pixel format limits**: Only DXT1 (`BC1`), DXT3 (`BC2`), DXT5 (`BC3`), 32-bit `BGRA`, and 8-bit `L8` (`-dx9` `R8_UNORM`) DDS textures work in GTA IV. Never convert upscaled replacements to BC7 or DX10 headers.
- **OpenRAGE cache path and game detection**: `openrage keys` writes `gta4.keys` to Windows `FOLDERID_RoamingAppData` (`openrage/gta4.keys`) because Rust ignores `%APPDATA%` overrides on Windows, and `openrage` requires `GTAIV.exe` in `--game` to treat a directory as GTA IV rather than GTA V.
- **Swizzled BC3 normals and RealPLKSR FP16 overflow**: `BC3` normal maps include `DXT5_NM` (`R=0, B=0, G=ny, A=nx`) and `RG0+Alpha` decals that fail naive blue-dominance checks, and `RealPLKSR-DySample-LN` (`ui_2x`) overflows/corrupts 32x32 checkerboards in FP16/`channels_last` so it must run in FP32 contiguous `NCHW` on UI paths only.
- **IMG3 `pad` flags, `RSC5` chunks, `buttons_360.wtd`, and `update/` overlaps**: `IMG3` entries store `(padding_bytes & 0x7FF) | 0x2000` in the `u16` `pad`/flags field (offset `14`) for `RSC5` entries (`GTAIV.exe` checks bit `0x2000` to register resources instead of plain files, else raising `RC20`), so read full `used_blocks * 2048` bytes for `RSC5` entries, set `| 0x2000` only in the TOC record while writing `padding_bytes` zeroes to the stream, and keep `rsc5_flags_for` at `ss <= 9` / `gs <= 10` (`<= 60` chunks per segment, matching the 128-chunk `datResourceMap` limit). FusionFix `update/pc/textures/buttons_360.wtd` embeds `memory:$...:` prefixes inside RSC5 names (strip only for lookup), and `65` FusionFix `update/` containers overlap base paths so `install_textures.py` must patch `update/` entries with base DDS fallbacks rather than overwriting them.

## Docs

- `README.md`: project overview, setup, commands, 8-shard walkthrough, DDS conversion/installation workflow, and verified metrics.
- `RESEARCH.md`: dated evidence behind extraction toolchain, Kaggle upscaling model choices, DDS conversion, mipmap Texture Quality design, and cross-edition packaging.
