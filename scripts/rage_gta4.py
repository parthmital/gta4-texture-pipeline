"""Pure-Python GTA IV archive (IMG3, RPF2) and texture (RSC5, WTD, WDR, DDS) toolkit.

Purpose:
    Read and update GTA IV .img (IMG3), .rpf (RPF2), .wtd, and embedded .wdr
    textures cleanly without external archive tools, supporting all PC game
    editions and versions (1.0.0.4 through Complete Edition 1.2.0.59).

Inputs:
    Game executables (GTAIV.exe or EFLC.exe), .img/.rpf archives, .wtd/.wdr
    resources, and D3D9-compatible .dds files (DXT1, DXT3, DXT5, BGRA, L8).

Outputs:
    Updated RSC5 .wtd/.wdr resources and compacted IMG3/RPF2 archives.

Run:
    Imported as a library by scripts/convert_to_dds.py and scripts/install_textures.py.
"""

from __future__ import annotations

import hashlib
import os
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

KEY_SHA1 = bytes.fromhex("dea375ef1e6ef2223a1221c2c575c47bf17efa5e")
AES_ROUNDS = 16

IMG3_MAGIC = 0xA94E2A52
RPF2_MAGIC = b"RPF2"
RPF3_MAGIC = b"RPF3"
RSC5_MAGIC = b"RSC\x05"

ARCHIVE_BLOCK = 2048
MAX_IMG_ENTRY_BLOCKS = 0xFFFF
MAX_IMG_ENTRY_BYTES = MAX_IMG_ENTRY_BLOCKS * ARCHIVE_BLOCK
MAX_PACKAGE_END = 0x7FFF_FF00

SYSTEM_BASE = 0x5000_0000
GRAPHICS_BASE = 0x6000_0000
DATA_ALIGN = 256

D3D9_B8G8R8A8 = 21
D3D9_B8G8R8X8 = 22
D3D9_B5G5R5A1 = 25
D3D9_A8 = 28
D3D9_R8G8B8A8 = 32
D3D9_L8 = 50
D3D9_DXT1 = 0x3154_5844
D3D9_DXT3 = 0x3354_5844
D3D9_DXT5 = 0x3554_5844

FOURCC_TO_D3D9 = {
    b"DXT1": D3D9_DXT1,
    b"DXT2": D3D9_DXT3,
    b"DXT3": D3D9_DXT3,
    b"DXT4": D3D9_DXT5,
    b"DXT5": D3D9_DXT5,
}

D3D9_NAMES = {
    D3D9_DXT1: "BC1",
    D3D9_DXT3: "BC2",
    D3D9_DXT5: "BC3",
    D3D9_B8G8R8A8: "BGRA",
    D3D9_B8G8R8X8: "BGRX",
    D3D9_R8G8B8A8: "RGBA",
    D3D9_B5G5R5A1: "B5G5R5A1",
    D3D9_A8: "A8",
    D3D9_L8: "L8",
}

BLOCK_BYTES = {
    D3D9_DXT1: 8,
    D3D9_DXT3: 16,
    D3D9_DXT5: 16,
}

BITS_PER_PIXEL = {
    D3D9_B8G8R8A8: 32,
    D3D9_B8G8R8X8: 32,
    D3D9_R8G8B8A8: 32,
    D3D9_B5G5R5A1: 16,
    D3D9_A8: 8,
    D3D9_L8: 8,
}

UNSAFE_NAME_RE = re.compile(r"^memory:\$[0-9a-fA-F]+,\d+,\d+:(.+)$")


@dataclass(frozen=True)
class DdsTexture:
    """Validated D3D9-compatible DDS texture payload."""

    name: str
    width: int
    height: int
    levels: int
    d3d9_format: int
    data: bytes

    @property
    def format_name(self) -> str:
        """Human-readable GTA IV format name."""
        return D3D9_NAMES.get(self.d3d9_format, hex(self.d3d9_format))


@dataclass
class GameInstallInfo:
    """Detected GTA IV installation metadata across editions and versions."""

    game_dir: Path
    exe_path: Path | None
    exe_name: str
    file_version: str
    edition: str
    has_tlad: bool
    has_tbogt: bool
    is_laa: bool
    has_asi_loader: bool
    has_fusionfix: bool
    has_update_dir: bool
    has_commandline_nomemrestrict: bool
    has_commandline_norestrictions: bool


def strip_gta4_texture_name(stored: str) -> str:
    """Strip FusionFix memory:$... prefix, pack:/ prefix, and .dds suffix."""
    match = UNSAFE_NAME_RE.match(stored)
    if match:
        stored = match.group(1)
    stored = stored.removeprefix("pack:/")
    if stored.lower().endswith(".dds"):
        stored = stored[:-4]
    return stored


def level_byte_size(d3d9_format: int, width: int, height: int, level: int) -> int:
    """Compute byte size of one mip level for a GTA IV D3D9 texture format."""
    lw = max(1, width >> level)
    lh = max(1, height >> level)
    if d3d9_format in BLOCK_BYTES:
        blocks_w = max(1, (lw + 3) // 4)
        blocks_h = max(1, (lh + 3) // 4)
        return blocks_w * blocks_h * BLOCK_BYTES[d3d9_format]
    bpp = BITS_PER_PIXEL.get(d3d9_format)
    if bpp is None:
        raise ValueError(f"Unsupported D3D9 format: {d3d9_format:#x}")
    return (lw * lh * bpp) // 8


def total_texture_bytes(d3d9_format: int, width: int, height: int, levels: int) -> int:
    """Compute total pixel buffer size across all mip levels."""
    return sum(
        level_byte_size(d3d9_format, width, height, lvl)
        for lvl in range(max(1, levels))
    )


def parse_dds(dds_bytes: bytes, name: str = "") -> DdsTexture:
    """Parse and validate a D3D9-compatible DDS file into a DdsTexture."""
    if len(dds_bytes) < 128 or dds_bytes[:4] != b"DDS ":
        raise ValueError("Not a valid DDS file.")
    hdr = struct.unpack_from("<31I", dds_bytes, 4)
    flags = hdr[1]
    height = hdr[2]
    width = hdr[3]
    levels = max(1, hdr[6]) if (flags & 0x20000) else 1
    pf_flags = hdr[19]
    fourcc = dds_bytes[84:88]
    rgb_bits = hdr[21]
    r_mask, _g_mask, _b_mask, _a_mask = hdr[22], hdr[23], hdr[24], hdr[25]
    caps2 = hdr[27]

    if caps2 & 0x20FE00:
        raise ValueError("Cubemap and volume DDS textures are not supported.")

    if pf_flags & 0x4:
        if fourcc == b"DX10":
            raise ValueError(
                "DX10 extended DDS headers (such as BC7) are not supported in GTA IV."
            )
        d3d9_fmt = FOURCC_TO_D3D9.get(fourcc)
        if d3d9_fmt is None:
            raise ValueError(f"Unsupported DDS FourCC: {fourcc!r}.")
    elif pf_flags & 0x40:
        if rgb_bits == 32 and r_mask == 0x00FF_0000:
            d3d9_fmt = D3D9_B8G8R8A8 if (pf_flags & 0x1) else D3D9_B8G8R8X8
        elif rgb_bits == 32 and r_mask == 0x0000_00FF and (pf_flags & 0x1):
            d3d9_fmt = D3D9_R8G8B8A8
        elif rgb_bits == 16 and r_mask == 0x7C00 and (pf_flags & 0x1):
            d3d9_fmt = D3D9_B5G5R5A1
        else:
            raise ValueError(
                f"Unsupported uncompressed RGB DDS format ({rgb_bits}-bit, r_mask={r_mask:#x})."
            )
    elif rgb_bits == 8 and (pf_flags & 0x2):
        d3d9_fmt = D3D9_A8
    elif rgb_bits == 8 and (pf_flags & 0x20000):
        d3d9_fmt = D3D9_L8
    else:
        raise ValueError(
            f"Unsupported DDS pixel format (pf_flags={pf_flags:#x}, bits={rgb_bits})."
        )

    need = total_texture_bytes(d3d9_fmt, width, height, levels)
    payload = dds_bytes[128 : 128 + need]
    if len(payload) < need:
        raise ValueError(
            f"DDS data too short: got {len(payload)} bytes, expected {need}."
        )
    return DdsTexture(
        name=name,
        width=width,
        height=height,
        levels=levels,
        d3d9_format=d3d9_fmt,
        data=payload,
    )


def find_gta4_key(exe_path: Path) -> bytes:
    """Locate the 32-byte GTA IV AES-256 key inside GTAIV.exe or EFLC.exe by SHA-1."""
    data = exe_path.read_bytes()
    sha1 = hashlib.sha1
    # Fast anchor check first: key sits in .rdata/.data, scan 4-byte aligned offsets.
    limit = len(data) - 32 + 1
    mv = memoryview(data)
    for pos in range(0, limit, 4):
        if sha1(mv[pos : pos + 32]).digest() == KEY_SHA1:
            return bytes(mv[pos : pos + 32])
    raise RuntimeError(f"Could not find GTA IV archive key in {exe_path}.")


def aes_ecb_16_decrypt(key: bytes, data: bytes) -> bytes:
    """Decrypt data in place-equivalent with 16-round AES-256-ECB on 16-byte blocks."""
    full_len = len(data) - (len(data) % 16)
    if full_len == 0:
        return data
    buf = data[:full_len]
    cipher = Cipher(algorithms.AES(key), modes.ECB())
    for _ in range(AES_ROUNDS):
        dec = cipher.decryptor()
        buf = dec.update(buf) + dec.finalize()
    return buf + data[full_len:]


def aes_ecb_16_encrypt(key: bytes, data: bytes) -> bytes:
    """Encrypt data with 16-round AES-256-ECB on 16-byte blocks."""
    full_len = len(data) - (len(data) % 16)
    if full_len == 0:
        return data
    buf = data[:full_len]
    cipher = Cipher(algorithms.AES(key), modes.ECB())
    for _ in range(AES_ROUNDS):
        enc = cipher.encryptor()
        buf = enc.update(buf) + enc.finalize()
    return buf + data[full_len:]


def rsc5_sizes(flags: int) -> tuple[int, int]:
    """Decode (system_size, graphics_size) from an RSC5 flags word."""
    sys_len = (flags & 0x7FF) << (((flags >> 11) & 0xF) + 8)
    gfx_len = ((flags >> 15) & 0x7FF) << (((flags >> 26) & 0xF) + 8)
    return sys_len, gfx_len


def rsc5_flags_for(
    system_len: int, graphics_len: int, top_flags: int
) -> tuple[int, int, int]:
    """Compute RSC5 page flags and padded segment lengths within GTA IV limits."""

    def _part(length: int, max_pref_shift: int) -> tuple[int, int, int]:
        if length == 0:
            return 0, 0, 0
        shift = 0
        while shift < max_pref_shift and (256 << (shift + 1)) * 16 <= length:
            shift += 1
        while True:
            page = 256 << shift
            count = (length + page - 1) // page
            # GTAIV.exe datResourceMap holds at most 128 chunks across sys + gfx;
            # keep <= 60 chunks per segment and <= 4 MiB gfx / 2 MiB sys chunks.
            chunks = (count // 16) + (count % 16).bit_count()
            if (count <= 0x7FF and chunks <= 60) or shift == 15:
                return count, shift, count * page
            shift += 1

    sc, ss, sys_padded = _part(system_len, 9)
    gc, gs, gfx_padded = _part(graphics_len, 10)
    new_flags = sc | (ss << 11) | (gc << 15) | (gs << 26) | (top_flags & 0xC000_0000)
    return new_flags, sys_padded, gfx_padded


def read_rsc5(raw: bytes) -> tuple[int, int, bytearray, bytearray]:
    """Decompress a GTA IV RSC5 resource into (kind, flags, system, graphics)."""
    if len(raw) < 12 or raw[:4] != RSC5_MAGIC:
        raise ValueError("Not an RSC5 resource.")
    kind, flags = struct.unpack_from("<II", raw, 4)
    sys_len, gfx_len = rsc5_sizes(flags)
    need = sys_len + gfx_len
    decomp = zlib.decompressobj()
    pages = decomp.decompress(raw[12:], need)
    if len(pages) < sys_len:
        raise ValueError(
            f"RSC5 decompressed {len(pages)} bytes, expected at least {sys_len}."
        )
    sys_mem = bytearray(pages[:sys_len])
    gfx_mem = bytearray(pages[sys_len : sys_len + gfx_len])
    if len(gfx_mem) < gfx_len:
        gfx_mem.extend(b"\x00" * (gfx_len - len(gfx_mem)))
    return kind, flags, sys_mem, gfx_mem


def write_rsc5(
    kind: int, flags: int, system: bytes | bytearray, graphics: bytes | bytearray
) -> bytes:
    """Compress system and graphics segments into a valid GTA IV RSC5 resource."""
    sys_len, gfx_len = rsc5_sizes(flags)
    if len(system) != sys_len or len(graphics) != gfx_len:
        raise ValueError(
            f"RSC5 segment size mismatch: got ({len(system)}, {len(graphics)}), expected ({sys_len}, {gfx_len})."
        )
    header = RSC5_MAGIC + struct.pack("<II", kind, flags)
    comp = zlib.compressobj(level=6)
    body = comp.compress(bytes(system)) + comp.compress(bytes(graphics)) + comp.flush()
    return header + body


def _read_cstr(buf: bytes | bytearray, offset: int, limit: int = 1024) -> str:
    if offset < 0 or offset >= len(buf):
        return ""
    end = buf.find(b"\x00", offset, min(len(buf), offset + limit))
    if end == -1:
        end = min(len(buf), offset + limit)
    return bytes(buf[offset:end]).decode("utf-8", errors="replace")


def _align_up(val: int, align: int) -> int:
    rem = val % align
    return val if rem == 0 else val + (align - rem)


def _valid_sys(sys_mem: bytearray, ptr: int, size: int = 1) -> bool:
    if ptr < SYSTEM_BASE:
        return False
    off = ptr - SYSTEM_BASE
    return off + size <= len(sys_mem)


def _patch_dictionary(
    sys_mem: bytearray,
    gfx_mem: bytearray,
    root_ptr: int,
    replacements: dict[str, DdsTexture],
    keep_graphics: bool,
) -> tuple[bytearray, int]:
    """Patch textures inside an RSC5 dictionary at root_ptr (standalone or embedded)."""
    if not _valid_sys(sys_mem, root_ptr, 0x20):
        raise ValueError("Dictionary root lies outside system memory.")
    root_off = root_ptr - SYSTEM_BASE
    list_ptr = struct.unpack_from("<I", sys_mem, root_off + 0x18)[0]
    count = struct.unpack_from("<H", sys_mem, root_off + 0x1C)[0]
    if count == 0:
        return bytearray(gfx_mem) if keep_graphics else bytearray(), 0
    if count > 4096 or not _valid_sys(sys_mem, list_ptr, count * 4):
        raise ValueError(f"Invalid texture dictionary list (count={count}).")

    tex_ptrs = struct.unpack_from(f"<{count}I", sys_mem, list_ptr - SYSTEM_BASE)
    replaced_count = 0

    new_gfx = bytearray(gfx_mem) if keep_graphics else bytearray()

    for tptr in tex_ptrs:
        if not _valid_sys(sys_mem, tptr, 0x50):
            raise ValueError(f"Texture entry {tptr:#x} lies outside system memory.")
        toff = tptr - SYSTEM_BASE
        name_ptr = struct.unpack_from("<I", sys_mem, toff + 0x14)[0]
        raw_name = (
            _read_cstr(sys_mem, name_ptr - SYSTEM_BASE)
            if name_ptr >= SYSTEM_BASE
            else ""
        )
        clean_name = strip_gta4_texture_name(raw_name).lower()

        orig_w, orig_h = struct.unpack_from("<HH", sys_mem, toff + 0x1C)
        orig_fmt = struct.unpack_from("<I", sys_mem, toff + 0x20)[0]
        orig_mips = max(1, sys_mem[toff + 0x27])

        ptr_48 = struct.unpack_from("<I", sys_mem, toff + 0x48)[0]
        ptr_44 = struct.unpack_from("<I", sys_mem, toff + 0x44)[0]
        if ptr_48 >= GRAPHICS_BASE:
            data_field = 0x48
            old_data_ptr = ptr_48
        elif ptr_44 >= GRAPHICS_BASE:
            data_field = 0x44
            old_data_ptr = ptr_44
        else:
            data_field = 0x48
            old_data_ptr = ptr_48

        rep = replacements.get(clean_name)
        if rep is not None:
            replaced_count += 1
            lvl0_size = level_byte_size(rep.d3d9_format, rep.width, rep.height, 0)
            stride = lvl0_size // max(1, rep.height)
            struct.pack_into("<HH", sys_mem, toff + 0x1C, rep.width, rep.height)
            struct.pack_into("<I", sys_mem, toff + 0x20, rep.d3d9_format)
            struct.pack_into("<H", sys_mem, toff + 0x24, stride)
            sys_mem[toff + 0x27] = rep.levels
            pixel_bytes = rep.data
            place_new = True
        else:
            if keep_graphics:
                place_new = False
                pixel_bytes = b""
            else:
                place_new = True
                need = total_texture_bytes(orig_fmt, orig_w, orig_h, orig_mips)
                old_off = old_data_ptr - GRAPHICS_BASE
                if old_off < 0 or old_off + need > len(gfx_mem):
                    raise ValueError(
                        f"Original texture {clean_name} pixels lie outside graphics memory."
                    )
                pixel_bytes = bytes(gfx_mem[old_off : old_off + need])

        if place_new:
            aligned = _align_up(len(new_gfx), DATA_ALIGN)
            if aligned > len(new_gfx):
                new_gfx.extend(b"\x00" * (aligned - len(new_gfx)))
            new_data_ptr = GRAPHICS_BASE + aligned
            new_gfx.extend(pixel_bytes)
            struct.pack_into("<I", sys_mem, toff + data_field, new_data_ptr)

    return new_gfx, replaced_count


def replace_textures_in_wtd(
    rsc5_bytes: bytes, replacements: dict[str, DdsTexture]
) -> tuple[bytes, int]:
    """Replace textures in a standalone .wtd RSC5 file and return (new_rsc5, replaced_count)."""
    kind, flags, sys_mem, gfx_mem = read_rsc5(rsc5_bytes)
    new_gfx, replaced = _patch_dictionary(
        sys_mem, gfx_mem, SYSTEM_BASE, replacements, keep_graphics=False
    )
    if replaced == 0:
        return rsc5_bytes, 0
    new_flags, sys_pad, gfx_pad = rsc5_flags_for(len(sys_mem), len(new_gfx), flags)
    if sys_pad > len(sys_mem):
        sys_mem.extend(b"\x00" * (sys_pad - len(sys_mem)))
    if gfx_pad > len(new_gfx):
        new_gfx.extend(b"\x00" * (gfx_pad - len(new_gfx)))
    return write_rsc5(kind, new_flags, sys_mem, new_gfx), replaced


def replace_textures_in_wdr(
    rsc5_bytes: bytes, replacements: dict[str, DdsTexture]
) -> tuple[bytes, int]:
    """Replace embedded textures in a .wdr RSC5 drawable and return (new_rsc5, replaced_count)."""
    kind, flags, sys_mem, gfx_mem = read_rsc5(rsc5_bytes)
    if not _valid_sys(sys_mem, SYSTEM_BASE, 0x10):
        return rsc5_bytes, 0
    shader_group = struct.unpack_from("<I", sys_mem, 0x08)[0]
    if not _valid_sys(sys_mem, shader_group, 0x08):
        return rsc5_bytes, 0
    txd_root = struct.unpack_from("<I", sys_mem, shader_group - SYSTEM_BASE + 0x04)[0]
    if not _valid_sys(sys_mem, txd_root, 0x20):
        return rsc5_bytes, 0
    new_gfx, replaced = _patch_dictionary(
        sys_mem, gfx_mem, txd_root, replacements, keep_graphics=True
    )
    if replaced == 0:
        return rsc5_bytes, 0
    new_flags, sys_pad, gfx_pad = rsc5_flags_for(len(sys_mem), len(new_gfx), flags)
    if sys_pad > len(sys_mem):
        sys_mem.extend(b"\x00" * (sys_pad - len(sys_mem)))
    if gfx_pad > len(new_gfx):
        new_gfx.extend(b"\x00" * (gfx_pad - len(new_gfx)))
    return write_rsc5(kind, new_flags, sys_mem, new_gfx), replaced


@dataclass
class ImgEntry:
    """Single entry inside an IMG3 archive."""

    name: str
    size_or_rsc_flags: int
    resource_type: int
    offset_block: int
    used_blocks: int
    pad: int
    replacement_data: bytes | None = None


class Img3Archive:
    """Reader and clean compacted writer for GTA IV IMG3 (.img) archives."""

    def __init__(self, path: Path, key: bytes | None) -> None:
        self.path = path
        self.key = key
        self.unknown = 0x00E9
        self.entries: list[ImgEntry] = []
        self._load()

    def _load(self) -> None:
        with self.path.open("rb") as fh:
            head = fh.read(20)
            if len(head) < 20:
                raise ValueError(f"Truncated IMG3 header: {self.path}.")
            magic = struct.unpack_from("<I", head, 0)[0]
            encrypted = magic != IMG3_MAGIC
            if encrypted:
                if self.key is None:
                    raise RuntimeError(f"AES key required to decrypt {self.path}.")
                head = aes_ecb_16_decrypt(self.key, head[:16]) + head[16:]
                magic = struct.unpack_from("<I", head, 0)[0]
                if magic != IMG3_MAGIC:
                    raise ValueError(f"Not a valid IMG3 archive: {self.path}.")
            _magic, _ver, count, toc_len, _item_sz, unk = struct.unpack_from(
                "<IIIIHH", head, 0
            )
            self.unknown = unk
            toc = fh.read(toc_len)
            if len(toc) < toc_len:
                raise ValueError(f"Truncated IMG3 table of contents: {self.path}.")
            if encrypted:
                assert self.key is not None
                toc = aes_ecb_16_decrypt(self.key, toc)

        names_raw = toc[count * 16 :].split(b"\x00")
        entries: list[ImgEntry] = []
        for idx in range(count):
            size_flags, res_type, off_blk, used_blk, pad = struct.unpack_from(
                "<IIIHH", toc, idx * 16
            )
            name = (
                names_raw[idx].decode("utf-8", errors="replace")
                if idx < len(names_raw)
                else ""
            )
            entries.append(ImgEntry(name, size_flags, res_type, off_blk, used_blk, pad))
        self.entries = entries

    def read_entry(self, entry: ImgEntry) -> bytes:
        """Read stored bytes for one entry (full blocks for RSC5, exact size for files)."""
        if entry.replacement_data is not None:
            return entry.replacement_data
        stored = entry.used_blocks * ARCHIVE_BLOCK
        with self.path.open("rb") as fh:
            fh.seek(entry.offset_block * ARCHIVE_BLOCK)
            raw = fh.read(stored)
        if (entry.size_or_rsc_flags & 0xC000_0000) == 0xC000_0000:
            return raw
        return raw[: min(entry.size_or_rsc_flags, len(raw))]

    def write_compacted(self, out_path: Path) -> None:
        """Write a clean compacted unencrypted IMG3 archive to out_path."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

        names_blob = b"".join(e.name.encode("utf-8") + b"\x00" for e in self.entries)
        toc_len = len(self.entries) * 16 + len(names_blob)
        data_start = _align_up(20 + toc_len, ARCHIVE_BLOCK)

        # Pass 1: build data stream into tmp_path starting at data_start, collecting offsets.
        updated_records: list[tuple[int, int, int, int, int]] = []
        cur_block = data_start // ARCHIVE_BLOCK

        with self.path.open("rb") as src_fh, tmp_path.open("wb") as dst_fh:
            dst_fh.write(b"\x00" * data_start)
            for entry in self.entries:
                if entry.replacement_data is not None:
                    raw = entry.replacement_data
                    blocks = (len(raw) + ARCHIVE_BLOCK - 1) // ARCHIVE_BLOCK
                    if blocks > MAX_IMG_ENTRY_BLOCKS:
                        raise ValueError(
                            f"{entry.name} ({len(raw)} bytes) exceeds IMG3 128 MiB entry limit."
                        )
                    pad_bytes = blocks * ARCHIVE_BLOCK - len(raw)
                    if len(raw) >= 12 and raw[:4] == RSC5_MAGIC:
                        kind, rsc_flags = struct.unpack_from("<II", raw, 4)
                        size_flags = rsc_flags | 0xC000_0000
                        res_type = kind
                        # GTAIV.exe checks bit 13 (0x2000) to treat IMG3 entries as RSC5 resources.
                        pad = (pad_bytes & 0x7FF) | 0x2000
                    else:
                        size_flags = len(raw)
                        res_type = 0
                        pad = pad_bytes & 0x7FF
                    dst_fh.write(raw)
                    if pad_bytes:
                        dst_fh.write(b"\x00" * pad_bytes)
                else:
                    blocks = entry.used_blocks
                    pad = entry.pad
                    size_flags = entry.size_or_rsc_flags
                    res_type = entry.resource_type
                    total_bytes = blocks * ARCHIVE_BLOCK
                    src_fh.seek(entry.offset_block * ARCHIVE_BLOCK)
                    remaining = total_bytes
                    while remaining > 0:
                        chunk = src_fh.read(min(remaining, 4 * 1024 * 1024))
                        if not chunk:
                            break
                        dst_fh.write(chunk)
                        remaining -= len(chunk)
                updated_records.append((size_flags, res_type, cur_block, blocks, pad))
                cur_block += blocks

            # Pass 2: write IMG3 header and table at offset 0.
            toc_buf = bytearray()
            for rec in updated_records:
                toc_buf.extend(struct.pack("<IIIHH", *rec))
            toc_buf.extend(names_blob)
            header = struct.pack(
                "<IIIIHH",
                IMG3_MAGIC,
                3,
                len(self.entries),
                len(toc_buf),
                16,
                self.unknown,
            )
            dst_fh.seek(0)
            dst_fh.write(header)
            dst_fh.write(toc_buf)

        os.replace(tmp_path, out_path)


@dataclass
class _RpfNode:
    name: str
    is_dir: bool
    w1: int = 0
    flags: int = 0
    w3: int = 0
    kind_byte: int | None = None
    offset: int = 0
    stored_len: int = 0
    raw_data: bytes | None = None
    children: list[_RpfNode] | None = None


class Rpf2Archive:
    """Reader and clean compacted writer for GTA IV RPF2 (.rpf) archives."""

    def __init__(self, path: Path, key: bytes | None) -> None:
        self.path = path
        self.key = key
        self.head = b""
        self.toc_len = 0
        self.encrypt_toc = False
        self.encrypt_data = False
        self.root: _RpfNode = _RpfNode("", is_dir=True, children=[])
        self._load()

    def _load(self) -> None:
        with self.path.open("rb") as fh:
            head = fh.read(24)
            if len(head) < 24 or head[:4] != RPF2_MAGIC:
                raise ValueError(f"Not an RPF2 archive: {self.path}.")
            self.head = head
            _magic, toc_len, count, _unk, enc_toc, enc_data = struct.unpack_from(
                "<4sIIIII", head, 0
            )
            self.toc_len = toc_len
            self.encrypt_toc = enc_toc != 0
            self.encrypt_data = enc_data != 0
            fh.seek(ARCHIVE_BLOCK)
            toc = fh.read(toc_len)
            if len(toc) < toc_len:
                raise ValueError(f"Truncated RPF2 table: {self.path}.")
            if self.encrypt_toc:
                if self.key is None:
                    raise RuntimeError(f"AES key required to decrypt {self.path}.")
                toc = aes_ecb_16_decrypt(self.key, toc)

        names_blob = toc[count * 16 :]

        def _name(i: int) -> str:
            w0 = struct.unpack_from("<I", toc, i * 16)[0]
            end = names_blob.find(b"\x00", w0)
            if end == -1:
                end = len(names_blob)
            return names_blob[w0:end].decode("utf-8", errors="replace")

        def _build(i: int) -> _RpfNode:
            _w0, w1, w2, w3 = struct.unpack_from("<IIII", toc, i * 16)
            name = _name(i)
            if w2 & 0x8000_0000:
                first = w2 & 0x7FFF_FFFF
                n = w3 & 0x3FFF_FFFF
                children = [_build(c) for c in range(first, first + n)]
                return _RpfNode(
                    name=name,
                    is_dir=True,
                    w1=w1,
                    flags=w3 & 0xC000_0000,
                    children=children,
                )
            if (w3 & 0xC000_0000) == 0xC000_0000:
                offset = w2 & 0x7FFF_FF00
                return _RpfNode(
                    name=name,
                    is_dir=False,
                    w1=w1,
                    w3=w3,
                    kind_byte=w2 & 0xFF,
                    offset=offset,
                    stored_len=w1,
                )
            stored = w3 & 0xBFFF_FFFF
            return _RpfNode(
                name=name, is_dir=False, w1=w1, w3=w3, offset=w2, stored_len=stored
            )

        self.root = _build(0)

    def iter_files(self) -> list[tuple[str, _RpfNode]]:
        """Return (virtual_path, node) for all files inside the RPF2."""
        out: list[tuple[str, _RpfNode]] = []

        def _walk(node: _RpfNode, prefix: str) -> None:
            for child in node.children or []:
                vp = f"{prefix}/{child.name}" if prefix else child.name
                if child.is_dir:
                    _walk(child, vp)
                else:
                    out.append((vp, child))

        _walk(self.root, "")
        return out

    def read_file(self, node: _RpfNode) -> bytes:
        """Read decrypted bytes for a file node inside the RPF2."""
        if node.raw_data is not None:
            data = node.raw_data
        else:
            with self.path.open("rb") as fh:
                fh.seek(node.offset)
                data = fh.read(node.stored_len)
        if self.encrypt_data:
            assert self.key is not None
            data = aes_ecb_16_decrypt(self.key, data)
        return data

    def set_file(self, node: _RpfNode, data: bytes) -> None:
        """Replace file node contents (handles RSC5 resource flags)."""
        stored = data
        if self.encrypt_data:
            assert self.key is not None
            stored = aes_ecb_16_encrypt(self.key, stored)
        if len(data) >= 12 and data[:4] == RSC5_MAGIC:
            kind, rsc_flags = struct.unpack_from("<II", data, 4)
            node.w1 = len(data)
            node.w3 = rsc_flags | 0xC000_0000
            node.kind_byte = kind & 0xFF
        else:
            node.w1 = len(data)
            node.w3 = len(data)
            node.kind_byte = None
        node.raw_data = stored
        node.stored_len = len(stored)

    def write_compacted(self, out_path: Path) -> None:
        """Write a clean compacted RPF2 archive preserving sorting and encryption."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

        def _sort(node: _RpfNode) -> None:
            if node.is_dir and node.children is not None:
                node.children.sort(key=lambda c: c.name.lower())
                for c in node.children:
                    _sort(c)

        _sort(self.root)

        order: list[tuple[_RpfNode, int]] = [(self.root, 0)]
        next_idx = 1
        i = 0
        while i < len(order):
            node, _ = order[i]
            if node.is_dir and node.children is not None:
                order[i] = (node, next_idx)
                next_idx += len(node.children)
                for c in node.children:
                    order.append((c, 0))
            i += 1

        names_len = sum(len(n.name.encode("utf-8")) + 1 for n, _ in order)
        need_toc = len(order) * 16 + names_len
        toc_len = max(self.toc_len, _align_up(need_toc, ARCHIVE_BLOCK))
        data_start = ARCHIVE_BLOCK + toc_len

        offsets = [0] * len(order)
        cur_off = data_start
        with self.path.open("rb") as src_fh, tmp_path.open("wb") as dst_fh:
            dst_fh.write(b"\x00" * data_start)
            for idx, (node, _) in enumerate(order):
                if node.is_dir:
                    continue
                if node.raw_data is not None:
                    raw = node.raw_data
                else:
                    src_fh.seek(node.offset)
                    raw = src_fh.read(node.stored_len)
                offsets[idx] = cur_off
                dst_fh.write(raw)
                padded = _align_up(len(raw), ARCHIVE_BLOCK)
                if padded > len(raw):
                    dst_fh.write(b"\x00" * (padded - len(raw)))
                cur_off += padded
                if cur_off > MAX_PACKAGE_END:
                    raise ValueError(f"{out_path} exceeded 2 GiB RPF2 limit.")

            entries_buf = bytearray()
            names_buf = bytearray()
            for idx, (node, first_child) in enumerate(order):
                name_at = len(names_buf)
                names_buf.extend(node.name.encode("utf-8"))
                names_buf.append(0)
                if node.is_dir:
                    w1 = node.w1
                    w2 = 0x8000_0000 | first_child
                    w3 = node.flags | len(node.children or [])
                elif node.kind_byte is not None:
                    w1 = node.w1
                    w2 = offsets[idx] | node.kind_byte
                    w3 = node.w3
                else:
                    w1 = node.w1
                    w2 = offsets[idx]
                    w3 = node.w3
                entries_buf.extend(struct.pack("<IIII", name_at, w1, w2, w3))

            toc_buf = bytearray(entries_buf + names_buf)
            toc_buf.extend(b"\x00" * (toc_len - len(toc_buf)))
            if self.encrypt_toc:
                assert self.key is not None
                toc_buf = bytearray(aes_ecb_16_encrypt(self.key, bytes(toc_buf)))

            head = bytearray(self.head)
            struct.pack_into("<II", head, 4, toc_len, len(order))
            dst_fh.seek(0)
            dst_fh.write(head)
            dst_fh.seek(ARCHIVE_BLOCK)
            dst_fh.write(toc_buf)

        os.replace(tmp_path, out_path)


def read_pe_info(exe_path: Path) -> tuple[bool, str]:
    """Read (is_large_address_aware, file_version_string) from a Windows PE executable."""
    data = exe_path.read_bytes()
    if len(data) < 64 or data[:2] != b"MZ":
        return False, "unknown"
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off : pe_off + 4] != b"PE\x00\x00":
        return False, "unknown"
    chars = struct.unpack_from("<H", data, pe_off + 22)[0]
    is_laa = bool(chars & 0x0020)

    # Search VS_FIXEDFILEINFO signature 0xFEEF04BD (4-byte aligned) for FileVersion.
    sig = b"\xbd\x04\xef\xfe"
    idx = data.find(sig)
    ver_str = "unknown"
    if idx != -1 and idx + 52 <= len(data):
        dw_ms, dw_ls = struct.unpack_from("<II", data, idx + 8)
        ver_str = f"{dw_ms >> 16}.{dw_ms & 0xFFFF}.{dw_ls >> 16}.{dw_ls & 0xFFFF}"
    return is_laa, ver_str


def detect_game_installation(game_dir: Path) -> GameInstallInfo:
    """Inspect a Grand Theft Auto IV directory and identify edition, version, and mods."""
    exe_path: Path | None = None
    exe_name = ""
    for candidate in ("GTAIV.exe", "EFLC.exe"):
        p = game_dir / candidate
        if p.is_file():
            exe_path = p
            exe_name = candidate
            break

    is_laa, file_version = read_pe_info(exe_path) if exe_path else (False, "unknown")
    has_tlad = (game_dir / "TLAD").is_dir()
    has_tbogt = (game_dir / "TBoGT").is_dir()
    has_pc = (game_dir / "pc").is_dir()

    if has_tlad and has_tbogt and has_pc:
        edition = (
            "GTA IV: The Complete Edition"
            if exe_name == "GTAIV.exe"
            else "Episodes from Liberty City"
        )
    elif has_tlad or has_tbogt:
        edition = "Episodes from Liberty City"
    else:
        edition = "GTA IV (Base)"

    asi_loaders = ("dinput8.dll", "xlive.dll", "dsound.dll", "binkw32.dll")
    has_asi_loader = any((game_dir / dll).is_file() for dll in asi_loaders[:3])
    has_fusionfix = (game_dir / "plugins" / "GTAIV.EFLC.FusionFix.asi").is_file() or (
        game_dir / "GTAIV.EFLC.FusionFix.asi"
    ).is_file()
    has_update_dir = (game_dir / "update").is_dir()

    cmd_path = game_dir / "commandline.txt"
    cmd_text = (
        cmd_path.read_text(encoding="utf-8", errors="ignore").lower()
        if cmd_path.is_file()
        else ""
    )
    return GameInstallInfo(
        game_dir=game_dir,
        exe_path=exe_path,
        exe_name=exe_name,
        file_version=file_version,
        edition=edition,
        has_tlad=has_tlad,
        has_tbogt=has_tbogt,
        is_laa=is_laa,
        has_asi_loader=has_asi_loader,
        has_fusionfix=has_fusionfix,
        has_update_dir=has_update_dir,
        has_commandline_nomemrestrict="-nomemrestrict" in cmd_text,
        has_commandline_norestrictions="-norestrictions" in cmd_text,
    )
