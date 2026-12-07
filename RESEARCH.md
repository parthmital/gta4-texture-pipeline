# Research

Purpose: dated evidence behind technology and design decisions. Read when: choosing or revisiting a tool, archive workflow, or replacement strategy.
Last verified: 2026-12-07.

## GTA IV Texture Extraction and Upscaled Replacement Toolchain (2026-12-07)

**Brief:** Extract every texture from Grand Theft Auto IV: The Complete Edition (with FusionFix and DXVK installed) into a separate folder for external upscaling, then replace the originals without breaking 32-bit engine compatibility or corrupting vanilla archives. Hard constraints: Windows 11, support IMG3, RPF2, RPF3, `.wtd`, and embedded `.wdr` textures, support higher-resolution replacements, and write non-destructively to the FusionFix `update` folder.

**Scope:** Searched official tool sites, GitHub repositories, source code, and GTA IV modding guides on 2026-12-07.

**Findings:**

- **OpenRAGE (`Two-Play/openRAGE`, v0.8.0, released 2026-12-07, GPL-3.0):** Reads all GTA IV Complete Edition `.img` (IMG3) and `.rpf` (RPF2, RPF3) archives plus loose `.wtd` files using keys derived from the user's `GTAIV.exe`. Exports `.wtd` and embedded `.wdr` textures to PNG and DDS. Accepts replacement `.dds` textures (DXT1, DXT3, DXT5, or 32-bit BGRA, not BC7) at higher resolutions, rebuilding `.wtd` dictionaries and appending larger `.wdr` pixel data within page-size limits, and writes overrides into FusionFix's `update/` folder by default. Note from CLI testing on 2026-12-07: `openrage textures` rejects loose `.wtd` files on disk, whereas `openrage extract <loose.wtd> --as png|dds` exports them cleanly. OpenRAGE does not convert `.whm` web page files.
- **RPFView and `rpfview-cli` (v0.19.0, released 2026-12-06, proprietary freeware):** `rpfview-cli export-textures` batch-exports `.wtd` and embedded `.wdr`, `.wdd`, and `.wft` textures to DDS or PNG. However, `rpfview-cli` has no texture-replacement command, and the RPFView GUI edits `.wtd` directly in game archives rather than `update/` while its GTA IV guide instructs keeping the same texture size.
- **SparkIV (`reditec/SparkIV`, v0.9.0-alpha.12, released 2026-12-06, GPL-3.0):** `SparkIV export` extracts `.wtd`, `.wdr`, `.wdd`, `.wft`, and `.whm` textures to PNG. Inspection of `src/RageLib/Textures/Texture.cs` and `docs/command-line.md` confirms `replace-texture` encodes into the existing buffer at the original dimensions, so it cannot re-inject upscaled resolutions. The older `ahmed605/SparkIV` repository is unmaintained.
- **OpenIV (last release January 2022, closed-source freeware):** GUI-only for GTA IV with no official batch CLI across hundreds of archives, though useful manually for openFormats (`.otd`) and building minimal `.img` overrides for `update/`.
- **`pyrpfiv` (MIT, Python):** Reads and writes encrypted RPF3 archives only, not IMG3 archives or `.wtd` texture payloads.
- **Runtime injectors (NVIDIA RTX Remix `xoxor4d/gta4-rtx`, Special K `SpecialKO/SpecialK`, Texmod, uMod):** RTX Remix requires replacing standard FusionFix and DXVK with its dedicated fork and capturing runtime hashes under path-tracing overhead. Special K hooks D3D9 at runtime only for rendered textures and conflicts with DXVK `d3d9.dll` unless chained. Texmod and uMod were reported only in search summaries as unstable with GTA IV streaming (primary docs not opened).

**Decision:** Adopt OpenRAGE v0.8.0 (`openrage.exe`) orchestrated by repo-local Python scripts as the primary extraction and replacement tool. Runner-up for extraction is `rpfview-cli` (useful if raw `.whm` or bulk `.dds` extraction without Python orchestration is needed, with `reditec/SparkIV` as an optional extractor for `.whm` web page images). Rejected `reditec/SparkIV` for replacement because it forces original texture dimensions.

**Sources:**

- Official tool docs and repositories (opened 2026-12-07): [OpenRAGE GTA IV docs](https://openrage.dev/gta-iv/), [OpenRAGE CLI docs](https://openrage.dev/cli/), [OpenRAGE Modding docs](https://openrage.dev/modding/), [Two-Play/openRAGE GitHub](https://github.com/Two-Play/openRAGE)
- Alternative tool docs and source (opened 2026-12-07): [RPFView GTA IV guide](https://rpfview.app/guides/gta4-img-files), [RPFView CLI docs](https://rpfview.app/cli), [RPFView Textures](https://rpfview.app/features/textures), [RPFView Changelog](https://rpfview.app/changelog), [reditec/SparkIV CLI docs](https://github.com/reditec/SparkIV/blob/master/docs/command-line.md), [reditec/SparkIV Texture.cs](https://github.com/reditec/SparkIV/blob/master/src/RageLib/Textures/Texture.cs), [gmroder/pyrpfiv](https://github.com/gmroder/pyrpfiv), [xoxor4d/gta4-rtx](https://github.com/xoxor4d/gta4-rtx), [SpecialKO/SpecialK](https://github.com/SpecialKO/SpecialK)
- Community modding guides (opened 2026-12-07): [Gillian's Modding Guide: Modloading](https://gillian-guide.github.io/extras/modloading/), [Gillian's Modding Guide: OpenIV](https://gillian-guide.github.io/resources/openiv/), [Gillian's Modding Guide: Additional Setup](https://gillian-guide.github.io/additional-setup/)
