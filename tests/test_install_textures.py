"""Integration tests for scripts/install_textures.py across editions and modes."""

from __future__ import annotations

import csv
import hashlib
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import install_textures as inst
import rage_gta4 as rg


def _make_fake_exe(path: Path, key: bytes, laa: bool = True) -> None:
    """Create a minimal PE executable embedding the GTA IV SHA-1-verified AES key."""
    buf = bytearray(0x400)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, 0x80)
    buf[0x80:0x84] = b"PE\x00\x00"
    chars = 0x0102 | (0x0020 if laa else 0)
    struct.pack_into("<H", buf, 0x80 + 22, chars)
    buf[0x100 : 0x100 + 32] = key
    # Fake VS_FIXEDFILEINFO for 1.0.8.0
    buf[0x200:0x204] = b"\xbd\x04\xef\xfe"
    struct.pack_into("<II", buf, 0x208, (1 << 16) | 0, (8 << 16) | 0)
    path.write_bytes(bytes(buf))


def _make_wtd(name: str, w: int = 4, h: int = 4) -> bytes:
    sys_mem = bytearray(0x1000)
    struct.pack_into("<IHH", sys_mem, 0x10, rg.SYSTEM_BASE + 0x30, 1, 1)
    struct.pack_into("<IHH", sys_mem, 0x18, rg.SYSTEM_BASE + 0x40, 1, 1)
    struct.pack_into("<I", sys_mem, 0x30, 0x12345678)
    struct.pack_into("<I", sys_mem, 0x40, rg.SYSTEM_BASE + 0x80)
    t = 0x80
    struct.pack_into("<I", sys_mem, t + 0x14, rg.SYSTEM_BASE + 0xE0)
    struct.pack_into("<HH", sys_mem, t + 0x1C, w, h)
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


def _make_dds_bytes(w: int, h: int, mips: int) -> bytes:
    hdr = [0] * 31
    hdr[0] = 124
    hdr[1] = 0x1007 | (0x20000 if mips > 1 else 0)
    hdr[2] = h
    hdr[3] = w
    hdr[6] = mips
    hdr[18] = 32
    hdr[19] = 0x4
    hdr[20] = rg.D3D9_DXT1
    hdr[26] = 0x1000
    payload = b"\xef" * rg.total_texture_bytes(rg.D3D9_DXT1, w, h, mips)
    return b"DDS " + struct.pack("<31I", *hdr) + payload


def _make_img3(entries: list[tuple[str, bytes]]) -> bytes:
    names = b"".join(n.encode("ascii") + b"\x00" for n, _ in entries)
    toc_len = len(entries) * 16 + len(names)
    data_start = ((20 + toc_len + 2047) // 2048) * 2048
    cur_blk = data_start // 2048
    recs = []
    blobs = bytearray()
    for _n, raw in entries:
        blks = (len(raw) + 2047) // 2048
        pad = blks * 2048 - len(raw)
        kind, flags = struct.unpack_from("<II", raw, 4)
        recs.append(
            struct.pack("<IIIHH", flags | 0xC000_0000, kind, cur_blk, blks, pad)
        )
        blobs.extend(raw)
        blobs.extend(b"\x00" * pad)
        cur_blk += blks
    head = struct.pack("<IIIIHH", rg.IMG3_MAGIC, 3, len(entries), toc_len, 16, 0x00E9)
    front = (head + b"".join(recs) + names).ljust(data_start, b"\x00")
    return front + bytes(blobs)


class InstallTexturesTests(unittest.TestCase):
    """Test FusionFix update/ mode, legacy direct mode, overlaps, and uninstall."""

    def _find_test_key(self) -> bytes:
        # Use a deterministic dummy key only if we test unencrypted archives,
        # OR mock find_gta4_key in test where key is needed.
        return b"\x11" * 32

    def _write_dds_dataset(
        self, dds_dir: Path, rows: list[tuple[str, str, str, int, int, int]]
    ) -> None:
        dds_dir.mkdir(parents=True, exist_ok=True)
        manifest = dds_dir / "manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "source_kind",
                    "container_vpath",
                    "texture_name",
                    "width",
                    "height",
                    "pixel_format",
                    "mip_levels",
                    "dds_bytes",
                    "dds_relpath",
                ]
            )
            for sk, cvp, tname, width, height, mips in rows:
                rel = f"assets/{cvp}/{tname}.dds"
                p = dds_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                data = _make_dds_bytes(width, height, mips)
                p.write_bytes(data)
                w.writerow([sk, cvp, tname, width, height, "BC1", mips, len(data), rel])

    def test_fusionfix_update_mode_preserves_existing_update_override_and_uninstalls(
        self,
    ) -> None:
        orig_sha1 = rg.KEY_SHA1
        key = self._find_test_key()
        rg.KEY_SHA1 = hashlib.sha1(key).digest()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                game = root / "game"
                dds = root / "dds"
                (game / "pc" / "models" / "cdimages").mkdir(parents=True)
                (game / "pc" / "textures").mkdir(parents=True)
                (game / "update" / "pc" / "textures").mkdir(parents=True)
                (game / "plugins").mkdir(parents=True)
                _make_fake_exe(game / "GTAIV.exe", key, laa=True)
                (game / "dinput8.dll").write_bytes(b"ual")
                (game / "plugins" / "GTAIV.EFLC.FusionFix.asi").write_bytes(b"ff")

                base_img = game / "pc/models/cdimages/weapons.img"
                orig_img_bytes = _make_img3([("gun.wtd", _make_wtd("gun", 4, 4))])
                base_img.write_bytes(orig_img_bytes)

                base_coronas = game / "pc/textures/coronas.wtd"
                base_coronas.write_bytes(_make_wtd("corona", 4, 4))
                upd_coronas = game / "update/pc/textures/coronas.wtd"
                orig_upd_coronas = _make_wtd("corona_ff", 4, 4)
                upd_coronas.write_bytes(orig_upd_coronas)

                self._write_dds_dataset(
                    dds,
                    [
                        (
                            "archived_wtd",
                            "pc/models/cdimages/weapons.img/gun.wtd",
                            "gun",
                            8,
                            8,
                            2,
                        ),
                        ("loose_wtd", "pc/textures/coronas.wtd", "corona", 8, 8, 2),
                        (
                            "loose_wtd",
                            "update/pc/textures/coronas.wtd",
                            "corona_ff",
                            16,
                            16,
                            3,
                        ),
                    ],
                )

                res = inst.install_textures(game, dds, mode="auto", workers=2)
                self.assertEqual(res["mode"], "update")
                self.assertEqual(res["error_count"], 0)
                self.assertEqual(res["patched_textures"], 2)

                # Base files remain untouched
                self.assertEqual(base_img.read_bytes(), orig_img_bytes)
                # update/weapons.img created and upgraded to 8x8
                upd_arc = rg.Img3Archive(
                    game / "update/pc/models/cdimages/weapons.img", key
                )
                _, _, sys_gun, _ = rg.read_rsc5(upd_arc.read_entry(upd_arc.entries[0]))
                self.assertEqual(
                    struct.unpack_from("<HH", sys_gun, 0x80 + 0x1C), (8, 8)
                )
                # update/coronas.wtd kept corona_ff identity (16x16), not overwritten by base corona!
                _, _, sys_cor, _ = rg.read_rsc5(upd_coronas.read_bytes())
                self.assertEqual(
                    struct.unpack_from("<HH", sys_cor, 0x80 + 0x1C), (16, 16)
                )
                self.assertIn("-nomemrestrict", (game / "commandline.txt").read_text())

                # Uninstall restores exact state
                un = inst.uninstall_textures(game)
                self.assertEqual(un["restored_files"], 1)
                self.assertEqual(un["removed_files"], 1)
                self.assertEqual(upd_coronas.read_bytes(), orig_upd_coronas)
                self.assertFalse(
                    (game / "update/pc/models/cdimages/weapons.img").exists()
                )
                self.assertFalse((game / "commandline.txt").exists())
        finally:
            rg.KEY_SHA1 = orig_sha1

    def test_legacy_direct_mode_skips_missing_episodes_and_restores_backups(
        self,
    ) -> None:
        orig_sha1 = rg.KEY_SHA1
        key = self._find_test_key()
        rg.KEY_SHA1 = hashlib.sha1(key).digest()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                game = root / "game"
                dds = root / "dds"
                (game / "pc" / "textures").mkdir(parents=True)
                _make_fake_exe(game / "GTAIV.exe", key, laa=False)
                loose = game / "pc/textures/hud.wtd"
                orig_loose = _make_wtd("hud_bg", 4, 4)
                loose.write_bytes(orig_loose)
                (game / "commandline.txt").write_text("-width 1920\n", encoding="utf-8")

                # Dataset includes TBoGT entry that doesn't exist on Base 1.0.4.0/1.0.8.0
                self._write_dds_dataset(
                    dds,
                    [
                        ("loose_wtd", "pc/textures/hud.wtd", "hud_bg", 8, 8, 2),
                        ("loose_wtd", "TBoGT/pc/textures/hud.wtd", "hud_e2", 8, 8, 2),
                    ],
                )

                res = inst.install_textures(game, dds, mode="auto", workers=2)
                self.assertEqual(res["mode"], "direct")
                self.assertFalse(res["is_laa"])
                self.assertEqual(res["patched_textures"], 1)
                _, _, sys_mem, _ = rg.read_rsc5(loose.read_bytes())
                self.assertEqual(
                    struct.unpack_from("<HH", sys_mem, 0x80 + 0x1C), (8, 8)
                )
                cmd_txt = (game / "commandline.txt").read_text()
                self.assertIn("-width 1920", cmd_txt)
                self.assertIn("-norestrictions", cmd_txt)

                inst.uninstall_textures(game)
                self.assertEqual(loose.read_bytes(), orig_loose)
                self.assertEqual(
                    (game / "commandline.txt").read_text(), "-width 1920\n"
                )
        finally:
            rg.KEY_SHA1 = orig_sha1


if __name__ == "__main__":
    unittest.main()
