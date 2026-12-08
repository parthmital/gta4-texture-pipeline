"""Unit tests for scripts/rage_gta4.py archive, RSC5, DDS, and texture writers."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import rage_gta4 as rg


def _build_dds(
    width: int,
    height: int,
    levels: int,
    *,
    fourcc: bytes | None = b"DXT1",
    pf_flags: int = 0x4,
    rgb_bits: int = 0,
    masks: tuple[int, int, int, int] = (0, 0, 0, 0),
    payload: bytes | None = None,
) -> bytes:
    hdr = [0] * 31
    hdr[0] = 124
    hdr[1] = 0x1007 | (0x20000 if levels > 1 else 0)
    hdr[2] = height
    hdr[3] = width
    hdr[6] = levels
    hdr[18] = 32
    hdr[19] = pf_flags
    hdr[20] = struct.unpack("<I", fourcc)[0] if fourcc else 0
    hdr[21] = rgb_bits
    hdr[22], hdr[23], hdr[24], hdr[25] = masks
    hdr[26] = 0x1000
    if payload is None:
        if fourcc == b"DXT1":
            d3d_fmt = rg.D3D9_DXT1
        elif fourcc == b"DXT5":
            d3d_fmt = rg.D3D9_DXT5
        elif rgb_bits == 32:
            d3d_fmt = rg.D3D9_B8G8R8A8
        else:
            d3d_fmt = rg.D3D9_L8
        payload = b"\xab" * rg.total_texture_bytes(d3d_fmt, width, height, levels)
    return b"DDS " + struct.pack("<31I", *hdr) + payload


def _build_synthetic_wtd(name: str = "stone", width: int = 4, height: int = 4) -> bytes:
    sys_mem = bytearray(0x1000)
    struct.pack_into("<IHH", sys_mem, 0x10, rg.SYSTEM_BASE + 0x30, 1, 1)
    struct.pack_into("<IHH", sys_mem, 0x18, rg.SYSTEM_BASE + 0x40, 1, 1)
    struct.pack_into("<I", sys_mem, 0x30, 0x12345678)
    struct.pack_into("<I", sys_mem, 0x40, rg.SYSTEM_BASE + 0x80)
    t = 0x80
    struct.pack_into("<I", sys_mem, t + 0x14, rg.SYSTEM_BASE + 0xE0)
    struct.pack_into("<HH", sys_mem, t + 0x1C, width, height)
    struct.pack_into("<I", sys_mem, t + 0x20, rg.D3D9_DXT1)
    struct.pack_into("<H", sys_mem, t + 0x24, 2)
    sys_mem[t + 0x27] = 1
    struct.pack_into("<I", sys_mem, t + 0x48, rg.GRAPHICS_BASE)
    cname = f"pack:/{name}.dds\x00".encode("ascii")
    sys_mem[0xE0 : 0xE0 + len(cname)] = cname

    gfx_mem = bytearray(0x1000)
    gfx_mem[:8] = b"\x11" * 8
    flags, sys_pad, gfx_pad = rg.rsc5_flags_for(len(sys_mem), len(gfx_mem), 0xC000_0000)
    sys_mem.extend(b"\x00" * (sys_pad - len(sys_mem)))
    gfx_mem.extend(b"\x00" * (gfx_pad - len(gfx_mem)))
    return rg.write_rsc5(8, flags, sys_mem, gfx_mem)


def _build_synthetic_wdr(name: str = "brick") -> bytes:
    wtd = _build_synthetic_wtd(name=name, width=4, height=4)
    _, _, wtd_sys, _ = rg.read_rsc5(wtd)
    sys_mem = bytearray(0x1400)
    # Drawable root: shader group at 0x08 -> 0x50000100, shader group txd at +0x04 -> 0x50000200
    struct.pack_into("<I", sys_mem, 0x08, rg.SYSTEM_BASE + 0x100)
    struct.pack_into("<I", sys_mem, 0x104, rg.SYSTEM_BASE + 0x200)
    # Copy wtd_sys shifted by +0x200 into sys_mem[0x200:]
    sys_mem[0x200 : 0x200 + 0x100] = wtd_sys[:0x100]
    for ptr_off in (0x210, 0x218, 0x240, 0x280 + 0x14):
        val = struct.unpack_from("<I", sys_mem, ptr_off)[0]
        struct.pack_into("<I", sys_mem, ptr_off, val + 0x200)
    # Graphics: first 0x800 bytes are vertex/index buffers, texture sits at +0x800
    gfx_mem = bytearray(0x1000)
    gfx_mem[:0x800] = b"\x22" * 0x800
    gfx_mem[0x800:0x808] = b"\x33" * 8
    struct.pack_into("<I", sys_mem, 0x280 + 0x48, rg.GRAPHICS_BASE + 0x800)

    flags, sys_pad, gfx_pad = rg.rsc5_flags_for(len(sys_mem), len(gfx_mem), 0xC000_0000)
    sys_mem.extend(b"\x00" * (sys_pad - len(sys_mem)))
    gfx_mem.extend(b"\x00" * (gfx_pad - len(gfx_mem)))
    return rg.write_rsc5(110, flags, sys_mem, gfx_mem)


class RageGta4Tests(unittest.TestCase):
    """Contract and invariant tests for GTA IV formats."""

    def test_dds_parser_accepts_gta4_and_rejects_bc7(self) -> None:
        dxt1 = _build_dds(64, 64, 5, fourcc=b"DXT1")
        parsed = rg.parse_dds(dxt1, "wall")
        self.assertEqual((parsed.width, parsed.height, parsed.levels), (64, 64, 5))
        self.assertEqual(parsed.d3d9_format, rg.D3D9_DXT1)
        self.assertEqual(
            len(parsed.data), rg.total_texture_bytes(rg.D3D9_DXT1, 64, 64, 5)
        )

        l8 = _build_dds(
            32, 16, 1, fourcc=None, pf_flags=0x20000, rgb_bits=8, masks=(0xFF, 0, 0, 0)
        )
        parsed_l8 = rg.parse_dds(l8, "vol")
        self.assertEqual(parsed_l8.d3d9_format, rg.D3D9_L8)
        self.assertEqual(len(parsed_l8.data), 512)

        dx10 = (
            b"DDS "
            + struct.pack(
                "<31I",
                124,
                0x1007,
                4,
                4,
                16,
                0,
                1,
                *([0] * 11),
                32,
                0x4,
                0x30315844,
                0,
                0,
                0,
                0,
                0,
                0x1000,
                0,
                0,
                0,
                0,
            )
            + b"\x00" * 36
        )
        with self.assertRaises(ValueError):
            rg.parse_dds(dx10)

    def test_strip_gta4_texture_name_handles_fusionfix_memory_prefix(self) -> None:
        self.assertEqual(
            rg.strip_gta4_texture_name("memory:$01a2b3c4,128,0:pack:/ui_icon.dds"),
            "ui_icon",
        )
        self.assertEqual(rg.strip_gta4_texture_name("pack:/Road_01.DDS"), "Road_01")

    def test_wtd_upscale_replacement_updates_shape_and_pixels(self) -> None:
        orig = _build_synthetic_wtd("stone", 4, 4)
        new_dds = rg.parse_dds(
            _build_dds(
                16,
                16,
                3,
                fourcc=b"DXT5",
                payload=b"\xcd" * rg.total_texture_bytes(rg.D3D9_DXT5, 16, 16, 3),
            ),
            "stone",
        )
        updated, count = rg.replace_textures_in_wtd(orig, {"stone": new_dds})
        self.assertEqual(count, 1)
        kind, _flags, sys_mem, gfx_mem = rg.read_rsc5(updated)
        self.assertEqual(kind, 8)
        w, h = struct.unpack_from("<HH", sys_mem, 0x80 + 0x1C)
        fmt = struct.unpack_from("<I", sys_mem, 0x80 + 0x20)[0]
        mips = sys_mem[0x80 + 0x27]
        ptr = struct.unpack_from("<I", sys_mem, 0x80 + 0x48)[0]
        self.assertEqual((w, h, fmt, mips), (16, 16, rg.D3D9_DXT5, 3))
        off = ptr - rg.GRAPHICS_BASE
        self.assertEqual(bytes(gfx_mem[off : off + len(new_dds.data)]), new_dds.data)

    def test_wdr_embedded_replacement_preserves_vertex_buffers(self) -> None:
        orig = _build_synthetic_wdr("brick")
        new_dds = rg.parse_dds(
            _build_dds(
                32,
                32,
                4,
                fourcc=b"DXT1",
                payload=b"\xef" * rg.total_texture_bytes(rg.D3D9_DXT1, 32, 32, 4),
            ),
            "brick",
        )
        updated, count = rg.replace_textures_in_wdr(orig, {"brick": new_dds})
        self.assertEqual(count, 1)
        kind, _flags, sys_mem, gfx_mem = rg.read_rsc5(updated)
        self.assertEqual(kind, 110)
        self.assertEqual(bytes(gfx_mem[:0x800]), b"\x22" * 0x800)
        ptr = struct.unpack_from("<I", sys_mem, 0x280 + 0x48)[0]
        self.assertGreaterEqual(ptr, rg.GRAPHICS_BASE + 0x1000)
        off = ptr - rg.GRAPHICS_BASE
        self.assertEqual(bytes(gfx_mem[off : off + len(new_dds.data)]), new_dds.data)

    def test_aes_16_round_and_img3_roundtrip(self) -> None:
        key = b"\x03" * 32
        plain = bytes(range(40))
        enc = rg.aes_ecb_16_encrypt(key, plain)
        self.assertNotEqual(enc[:32], plain[:32])
        self.assertEqual(enc[32:], plain[32:])
        self.assertEqual(rg.aes_ecb_16_decrypt(key, enc), plain)

        wtd = _build_synthetic_wtd("road", 4, 4)
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "test.img"
            toc_entries = struct.pack(
                "<IIIHH",
                0xC000_0000 | struct.unpack_from("<I", wtd, 8)[0],
                8,
                1,
                (len(wtd) + 2047) // 2048,
                ((len(wtd) + 2047) // 2048) * 2048 - len(wtd),
            )
            names = b"road.wtd\x00"
            toc = toc_entries + names
            head = struct.pack("<IIIIHH", rg.IMG3_MAGIC, 3, 1, len(toc), 16, 0x00E9)
            padded_head_toc = (head + toc).ljust(rg.ARCHIVE_BLOCK, b"\x00")
            padded_wtd = wtd.ljust(((len(wtd) + 2047) // 2048) * 2048, b"\x00")
            img_path.write_bytes(padded_head_toc + padded_wtd)

            arc = rg.Img3Archive(img_path, key=None)
            self.assertEqual(len(arc.entries), 1)
            new_dds = rg.parse_dds(_build_dds(8, 8, 2, fourcc=b"DXT1"), "road")
            new_wtd, cnt = rg.replace_textures_in_wtd(
                arc.read_entry(arc.entries[0]), {"road": new_dds}
            )
            self.assertEqual(cnt, 1)
            arc.entries[0].replacement_data = new_wtd
            out_img = Path(tmp) / "out.img"
            arc.write_compacted(out_img)

            arc2 = rg.Img3Archive(out_img, key=None)
            self.assertEqual(arc2.entries[0].pad & 0x2000, 0x2000)
            self.assertEqual(
                arc2.entries[0].used_blocks * rg.ARCHIVE_BLOCK
                - (arc2.entries[0].pad & 0x7FF),
                len(new_wtd),
            )
            _, _, sys2, _ = rg.read_rsc5(arc2.read_entry(arc2.entries[0]))
            self.assertEqual(struct.unpack_from("<HH", sys2, 0x80 + 0x1C), (8, 8))

    def test_img3_plain_entry_omits_rsc_flag_and_rsc5_caps_page_shift(self) -> None:
        wtd = _build_synthetic_wtd("road", 4, 4)
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "mixed.img"
            raw_dat = b"hello world"
            entries = [("road.wtd", wtd), ("note.dat", raw_dat)]
            names = b"".join(n.encode("ascii") + b"\x00" for n, _ in entries)
            toc_len = len(entries) * 16 + len(names)
            data_start = 2048
            recs = bytearray()
            blobs = bytearray()
            cur_blk = 1
            for name, raw in entries:
                blks = (len(raw) + 2047) // 2048
                pad_bytes = blks * 2048 - len(raw)
                if name.endswith(".wtd"):
                    kind, flags = struct.unpack_from("<II", raw, 4)
                    recs.extend(
                        struct.pack(
                            "<IIIHH",
                            flags | 0xC000_0000,
                            kind,
                            cur_blk,
                            blks,
                            pad_bytes | 0x2000,
                        )
                    )
                else:
                    recs.extend(
                        struct.pack("<IIIHH", len(raw), 0, cur_blk, blks, pad_bytes)
                    )
                blobs.extend(raw.ljust(blks * 2048, b"\x00"))
                cur_blk += blks
            head = struct.pack(
                "<IIIIHH", rg.IMG3_MAGIC, 3, len(entries), toc_len, 16, 0x00E9
            )
            img_path.write_bytes(
                (head + bytes(recs) + names).ljust(data_start, b"\x00") + bytes(blobs)
            )

            arc = rg.Img3Archive(img_path, key=None)
            arc.entries[0].replacement_data = _build_synthetic_wtd("road", 8, 8)
            arc.entries[1].replacement_data = b"updated text"
            out_img = Path(tmp) / "out.img"
            arc.write_compacted(out_img)

            arc2 = rg.Img3Archive(out_img, key=None)
            self.assertEqual(arc2.entries[0].pad & 0x2000, 0x2000)
            self.assertEqual(arc2.entries[1].pad & 0x2000, 0)
            self.assertEqual(arc2.read_entry(arc2.entries[1]), b"updated text")

        flags, sys_pad, gfx_pad = rg.rsc5_flags_for(
            13_631_488, 218_103_808, 0xC000_0000
        )
        ss = (flags >> 11) & 0xF
        gs = (flags >> 26) & 0xF
        sc = flags & 0x7FF
        gc = (flags >> 15) & 0x7FF
        self.assertLessEqual(ss, 9)
        self.assertLessEqual(gs, 10)
        self.assertLessEqual((sc // 16) + (sc % 16).bit_count(), 60)
        self.assertLessEqual((gc // 16) + (gc % 16).bit_count(), 60)
        self.assertGreaterEqual(sys_pad, 13_631_488)
        self.assertGreaterEqual(gfx_pad, 218_103_808)

    def test_rpf2_encrypted_roundtrip(self) -> None:
        key = b"\x07" * 32
        with tempfile.TemporaryDirectory() as tmp:
            rpf_path = Path(tmp) / "test.rpf"
            names = b"/\x00ped.wtd\x00"
            wtd = _build_synthetic_wtd("ped_diff", 4, 4)
            kind, flags = struct.unpack_from("<II", wtd, 4)
            toc = bytearray()
            toc.extend(struct.pack("<IIII", 0, 2, 0x8000_0001, 1))
            toc.extend(
                struct.pack("<IIII", 2, len(wtd), 0x1000 | kind, flags | 0xC000_0000)
            )
            toc.extend(names)
            toc.extend(b"\x00" * (0x800 - len(toc)))
            enc_toc = rg.aes_ecb_16_encrypt(key, bytes(toc))
            head = struct.pack("<4sIIIII", b"RPF2", 0x800, 2, 0, 1, 0).ljust(
                0x800, b"\x00"
            )
            padded_wtd = wtd.ljust(((len(wtd) + 2047) // 2048) * 2048, b"\x00")
            rpf_path.write_bytes(head + enc_toc + padded_wtd)

            rpf = rg.Rpf2Archive(rpf_path, key=key)
            files = rpf.iter_files()
            self.assertEqual([vp for vp, _ in files], ["ped.wtd"])
            new_dds = rg.parse_dds(_build_dds(8, 8, 2, fourcc=b"DXT1"), "ped_diff")
            new_wtd, cnt = rg.replace_textures_in_wtd(
                rpf.read_file(files[0][1]), {"ped_diff": new_dds}
            )
            self.assertEqual(cnt, 1)
            rpf.set_file(files[0][1], new_wtd)
            out_rpf = Path(tmp) / "out.rpf"
            rpf.write_compacted(out_rpf)

            rpf2 = rg.Rpf2Archive(out_rpf, key=key)
            files2 = rpf2.iter_files()
            _, _, sys2, _ = rg.read_rsc5(rpf2.read_file(files2[0][1]))
            self.assertEqual(struct.unpack_from("<HH", sys2, 0x80 + 0x1C), (8, 8))


if __name__ == "__main__":
    unittest.main()
