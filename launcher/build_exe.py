#!/usr/bin/env python3
"""
Build and verify the standalone Windows amd64 executable (`tidecast.exe`).

Steps performed:
  1. Reads `__version__` from `fisch_macro/__init__.py`.
  2. Packages current repo source into `launcher/tidecast_app.zip` (excluding caches/user data).
  3. Generates `launcher/tidecast_windows_amd64.syso` (AMD64 COFF `.rsrc` object) embedding:
       - `RT_ICON` (3) & `RT_GROUP_ICON` (14) from `assets/tidecast.ico`
         (spec-compliant 32-bit BGRA DIBs for 16..128px + PNG for 256px)
       - `RT_VERSION` (16) Windows file/product version properties (`VS_VERSIONINFO`)
       - `RT_MANIFEST` (24) Per-Monitor V2 DPI awareness, Common Controls v6, `asInvoker`
  4. Cross-compiles `launcher/` via `GOOS=windows GOARCH=amd64 go build -trimpath -ldflags="-H windowsgui -s -w"`.
  5. Parses and verifies the resulting PE binary (`MZ`, `PE`, `AMD64`, GUI subsystem=2,
     and full 3-level `.rsrc` tree integrity for icon, version info, and manifest).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from PIL import Image  # type: ignore
except ImportError:  # pragma: no cover - optional fallback
    Image = None  # type: ignore

# PE / COFF constants
IMAGE_FILE_MACHINE_AMD64 = 0x8664
IMAGE_SCN_CNT_INITIALIZED_DATA = 0x00000040
IMAGE_SCN_MEM_READ = 0x40000000
IMAGE_REL_AMD64_ADDR32NB = 0x0003
IMAGE_SYM_CLASS_STATIC = 3
IMAGE_SUBSYSTEM_WINDOWS_GUI = 2
PE32PLUS_MAGIC = 0x020B

# Windows Resource Type IDs
RT_ICON = 3
RT_GROUP_ICON = 14
RT_VERSION = 16
RT_MANIFEST = 24
LANG_EN_US = 0x0409

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

_TOP_LEVEL_BUNDLE_FILES = (
    "main.py",
    "requirements.txt",
    "launch.ps1",
    "run_windows.bat",
    "README.md",
)

_VERSION_RE = re.compile(r'^\s*__version__\s*=\s*["\']([^"\']+)["\']', re.MULTILINE)


@dataclass(frozen=True)
class IconFrame:
    width: int
    height: int
    data: bytes
    is_png: bool


def read_app_version(repo_root: Path) -> Tuple[str, Tuple[int, int, int, int]]:
    """Read `__version__` from `fisch_macro/__init__.py`."""
    init_py = repo_root / "fisch_macro" / "__init__.py"
    text = init_py.read_text(encoding="utf-8")
    m = _VERSION_RE.search(text)
    if not m:
        raise RuntimeError(f"Could not locate __version__ in {init_py}")
    ver_str = m.group(1).strip().lstrip("vV")
    nums = [int(x) for x in re.findall(r"\d+", ver_str.split("-", 1)[0].split("+", 1)[0])]
    while len(nums) < 4:
        nums.append(0)
    return ver_str, (nums[0], nums[1], nums[2], nums[3])


def build_app_zip(repo_root: Path, zip_path: Path) -> Tuple[int, str]:
    """Package tidecast. Python source & assets into launcher/tidecast_app.zip."""
    entries: List[Tuple[str, Path]] = []

    for name in _TOP_LEVEL_BUNDLE_FILES:
        p = repo_root / name
        if p.is_file():
            entries.append((name, p))

    pkg_dir = repo_root / "fisch_macro"
    for p in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(repo_root).as_posix()
        entries.append((rel, p))

    assets_dir = repo_root / "assets"
    if assets_dir.is_dir():
        for p in sorted(assets_dir.rglob("*")):
            if p.is_file() and not p.name.startswith("."):
                rel = p.relative_to(repo_root).as_posix()
                entries.append((rel, p))

    rel_names = {rel for rel, _ in entries}
    for required in ("main.py", "fisch_macro/__init__.py", "requirements.txt", "assets/tidecast.ico"):
        if required not in rel_names:
            raise RuntimeError(f"Required bundle file missing: {required}")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel, src in entries:
            zf.write(src, arcname=rel)

    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()[:16]
    return len(entries), digest


def _png_to_icon_dib(png_bytes: bytes, expected_w: int, expected_h: int) -> bytes:
    """
    Convert an RGBA PNG icon frame into a Windows 32-bit BGRA icon DIB
    (40-byte BITMAPINFOHEADER + bottom-up BGRA XOR bitmap + bottom-up 1-bit AND mask).
    """
    if Image is None:
        return png_bytes

    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    if img.size != (expected_w, expected_h):
        img = img.resize((expected_w, expected_h), Image.Resampling.LANCZOS)

    w, h = img.size
    rgba = img.tobytes()

    xor_rows = bytearray()
    and_row_stride = ((w + 31) // 32) * 4
    and_rows = bytearray()

    for y in range(h - 1, -1, -1):
        row_start = y * w * 4
        and_row = bytearray(and_row_stride)
        for x in range(w):
            px = row_start + x * 4
            r, g, b, a = rgba[px], rgba[px + 1], rgba[px + 2], rgba[px + 3]
            xor_rows.extend((b, g, r, a))
            if a == 0:
                and_row[x >> 3] |= 1 << (7 - (x & 7))
        and_rows.extend(and_row)

    img_size = len(xor_rows) + len(and_rows)
    header = struct.pack(
        "<IiiHHIIiiII",
        40,        # biSize
        w,         # biWidth
        h * 2,     # biHeight (XOR + AND)
        1,         # biPlanes
        32,        # biBitCount
        0,         # biCompression (BI_RGB)
        img_size,  # biSizeImage
        0,         # biXPelsPerMeter
        0,         # biYPelsPerMeter
        0,         # biClrUsed
        0,         # biClrImportant
    )
    dib = header + bytes(xor_rows) + bytes(and_rows)
    expected_len = 40 + w * h * 4 + and_row_stride * h
    assert len(dib) == expected_len, f"DIB size mismatch: {len(dib)} != {expected_len}"
    return dib


def load_icon_frames(ico_path: Path) -> List[IconFrame]:
    """Parse an .ico file and produce Windows PE RT_ICON frames (DIB for <256px, PNG for 256px)."""
    raw = ico_path.read_bytes()
    if len(raw) < 6:
        raise ValueError(f"Invalid ICO file (too small): {ico_path}")
    reserved, ico_type, count = struct.unpack_from("<HHH", raw, 0)
    if reserved != 0 or ico_type != 1 or count == 0:
        raise ValueError(f"Invalid ICO header in {ico_path}: reserved={reserved}, type={ico_type}, count={count}")

    frames: List[IconFrame] = []
    for i in range(count):
        off = 6 + i * 16
        bw, bh, _colors, _res, _planes, _bpp, size, img_off = struct.unpack_from("<BBBBHHII", raw, off)
        w = bw if bw != 0 else 256
        h = bh if bh != 0 else 256
        payload = raw[img_off : img_off + size]
        if len(payload) != size:
            raise ValueError(f"Truncated ICO frame {i} in {ico_path}")

        is_png = payload.startswith(PNG_MAGIC)
        if is_png and w < 256 and h < 256 and Image is not None:
            payload = _png_to_icon_dib(payload, w, h)
            is_png = False
        frames.append(IconFrame(width=w, height=h, data=payload, is_png=is_png))

    frames.sort(key=lambda f: (f.width, f.height))
    return frames


def build_group_icon_blob(frames: List[IconFrame]) -> bytes:
    """Build Windows RT_GROUP_ICON (GRPICONDIR + GRPICONDIRENTRY[]) referencing RT_ICON IDs 1..N."""
    out = bytearray(struct.pack("<HHH", 0, 1, len(frames)))
    for idx, frame in enumerate(frames, start=1):
        bw = 0 if frame.width >= 256 else frame.width
        bh = 0 if frame.height >= 256 else frame.height
        out.extend(
            struct.pack(
                "<BBBBHHIH",
                bw,               # bWidth
                bh,               # bHeight
                0,                # bColorCount
                0,                # bReserved
                1,                # wPlanes
                32,               # wBitCount
                len(frame.data),  # dwBytesInRes
                idx,              # nID (RT_ICON resource ID)
            )
        )
    return bytes(out)


def _pad4(buf: bytearray) -> None:
    rem = len(buf) & 3
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def _ver_block(
    key: str,
    value: bytes = b"",
    w_type: int = 1,
    value_len_override: Optional[int] = None,
    children: Optional[List[bytes]] = None,
) -> bytes:
    """Encode a Win32 VS_VERSIONINFO tree node with exact 4-byte alignment from block start."""
    out = bytearray(6)
    out.extend(key.encode("utf-16-le") + b"\x00\x00")
    _pad4(out)
    if value:
        out.extend(value)
    if children:
        _pad4(out)
        for idx, child in enumerate(children):
            out.extend(child)
            if idx + 1 < len(children):
                _pad4(out)

    w_len = len(out)
    w_val_len = value_len_override if value_len_override is not None else len(value)
    struct.pack_into("<HHH", out, 0, w_len, w_val_len, w_type)
    return bytes(out)


def build_version_info_blob(ver_str: str, ver_tuple: Tuple[int, int, int, int]) -> bytes:
    """Build Win32 RT_VERSION (VS_VERSIONINFO) resource binary payload."""
    major, minor, patch, build = ver_tuple
    ver_ms = ((major & 0xFFFF) << 16) | (minor & 0xFFFF)
    ver_ls = ((patch & 0xFFFF) << 16) | (build & 0xFFFF)

    fixed_info = struct.pack(
        "<13I",
        0xFEEF04BD,  # dwSignature
        0x00010000,  # dwStrucVersion (1.0)
        ver_ms,      # dwFileVersionMS
        ver_ls,      # dwFileVersionLS
        ver_ms,      # dwProductVersionMS
        ver_ls,      # dwProductVersionLS
        0x0000003F,  # dwFileFlagsMask
        0x00000000,  # dwFileFlags
        0x00040004,  # dwFileOS (VOS_NT_WINDOWS32)
        0x00000001,  # dwFileType (VFT_APP)
        0x00000000,  # dwFileSubtype
        0x00000000,  # dwFileDateMS
        0x00000000,  # dwFileDateLS
    )

    strings = [
        ("CompanyName", "tidecast."),
        ("FileDescription", "tidecast. — External Screen-Vision Fisch Macro"),
        ("FileVersion", ver_str),
        ("InternalName", "tidecast"),
        ("OriginalFilename", "tidecast.exe"),
        ("ProductName", "tidecast."),
        ("ProductVersion", ver_str),
    ]
    string_nodes: List[bytes] = []
    for k, v in strings:
        encoded = v.encode("utf-16-le") + b"\x00\x00"
        # Win32 spec: for wType==1 text String entries, wValueLength is WCHAR count incl. NUL.
        string_nodes.append(_ver_block(k, value=encoded, w_type=1, value_len_override=len(v) + 1))

    string_table = _ver_block("040904B0", w_type=1, children=string_nodes)
    string_file_info = _ver_block("StringFileInfo", w_type=1, children=[string_table])

    translation = struct.pack("<HH", LANG_EN_US, 0x04B0)
    var_node = _ver_block("Translation", value=translation, w_type=0, value_len_override=len(translation))
    var_file_info = _ver_block("VarFileInfo", w_type=1, children=[var_node])

    return _ver_block(
        "VS_VERSION_INFO",
        value=fixed_info,
        w_type=0,
        value_len_override=len(fixed_info),
        children=[string_file_info, var_file_info],
    )


def build_manifest_blob(ver_tuple: Tuple[int, int, int, int]) -> bytes:
    """Build Win32 RT_MANIFEST XML with PerMonitorV2 DPI awareness, asInvoker, and Common Controls v6."""
    ver4 = ".".join(str(x) for x in ver_tuple)
    xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <assemblyIdentity version="{ver4}" processorArchitecture="amd64" name="tidecast.launcher" type="win32"/>
  <description>tidecast. — External Screen-Vision Fisch Macro</description>
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">
    <security>
      <requestedPrivileges>
        <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
      </requestedPrivileges>
    </security>
  </trustInfo>
  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1">
    <application>
      <supportedOS Id="{{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}}"/>
      <supportedOS Id="{{1f676c76-80e1-4239-95bb-83d0f6d0da78}}"/>
      <supportedOS Id="{{4a2f28e3-53b9-4441-ba9c-d69d4a4a6e38}}"/>
      <supportedOS Id="{{35138b9a-5d96-4fbd-8e2d-a2440225f93a}}"/>
    </application>
  </compatibility>
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true/pm</dpiAware>
      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2, PerMonitor</dpiAwareness>
      <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>
    </windowsSettings>
  </application>
  <dependency>
    <dependentAssembly>
      <assemblyIdentity type="win32" name="Microsoft.Windows.Common-Controls" version="6.0.0.0" processorArchitecture="*" publicKeyToken="6595b64144ccf1df" language="*"/>
    </dependentAssembly>
  </dependency>
</assembly>
"""
    return xml.encode("utf-8")


def pack_rsrc_coff_amd64(resources: Dict[int, Dict[int, Dict[int, bytes]]]) -> bytes:
    """
    Build a deterministic Windows AMD64 COFF object (.syso) containing a `.rsrc` section
    with a sorted 3-level resource directory tree (Type -> ID -> Lang) and ADDR32NB relocations.
    """
    sorted_types = sorted(resources.keys())

    # Pre-compute exact byte offsets of all directories, data entries, and payloads within `.rsrc`.
    cursor = 0
    root_off = cursor
    cursor += 16 + 8 * len(sorted_types)

    type_dir_offsets: Dict[int, int] = {}
    for rtype in sorted_types:
        type_dir_offsets[rtype] = cursor
        cursor += 16 + 8 * len(resources[rtype])

    lang_dir_offsets: Dict[Tuple[int, int], int] = {}
    for rtype in sorted_types:
        for rid in sorted(resources[rtype].keys()):
            lang_dir_offsets[(rtype, rid)] = cursor
            cursor += 16 + 8 * len(resources[rtype][rid])

    data_entry_offsets: Dict[Tuple[int, int, int], int] = {}
    leaf_order: List[Tuple[int, int, int]] = []
    for rtype in sorted_types:
        for rid in sorted(resources[rtype].keys()):
            for lang in sorted(resources[rtype][rid].keys()):
                data_entry_offsets[(rtype, rid, lang)] = cursor
                leaf_order.append((rtype, rid, lang))
                cursor += 16

    # Align payload region to 8 bytes
    if cursor % 8:
        cursor += 8 - (cursor % 8)

    payload_offsets: Dict[Tuple[int, int, int], int] = {}
    for key in leaf_order:
        if cursor % 8:
            cursor += 8 - (cursor % 8)
        payload_offsets[key] = cursor
        rtype, rid, lang = key
        cursor += len(resources[rtype][rid][lang])

    if cursor % 4:
        cursor += 4 - (cursor % 4)
    total_rsrc_size = cursor

    rsrc = bytearray(total_rsrc_size)

    # Level 1: Root Directory (Types)
    struct.pack_into("<IIHHHH", rsrc, root_off, 0, 0, 0, 0, 0, len(sorted_types))
    for i, rtype in enumerate(sorted_types):
        struct.pack_into("<II", rsrc, root_off + 16 + i * 8, rtype, 0x80000000 | type_dir_offsets[rtype])

    # Level 2: Resource ID Directories
    for rtype in sorted_types:
        rids = sorted(resources[rtype].keys())
        off = type_dir_offsets[rtype]
        struct.pack_into("<IIHHHH", rsrc, off, 0, 0, 0, 0, 0, len(rids))
        for i, rid in enumerate(rids):
            struct.pack_into("<II", rsrc, off + 16 + i * 8, rid, 0x80000000 | lang_dir_offsets[(rtype, rid)])

    # Level 3: Language Directories
    for rtype in sorted_types:
        for rid in sorted(resources[rtype].keys()):
            langs = sorted(resources[rtype][rid].keys())
            off = lang_dir_offsets[(rtype, rid)]
            struct.pack_into("<IIHHHH", rsrc, off, 0, 0, 0, 0, 0, len(langs))
            for i, lang in enumerate(langs):
                # High bit CLEAR -> points to IMAGE_RESOURCE_DATA_ENTRY
                struct.pack_into("<II", rsrc, off + 16 + i * 8, lang, data_entry_offsets[(rtype, rid, lang)])

    # Data Entries + Payloads + Relocations
    relocs = bytearray()
    for key in leaf_order:
        rtype, rid, lang = key
        payload = resources[rtype][rid][lang]
        entry_off = data_entry_offsets[key]
        pay_off = payload_offsets[key]

        # OffsetToData holds relative offset inside `.rsrc`; Go linker adds `.rsrc` RVA via ADDR32NB.
        struct.pack_into("<IIII", rsrc, entry_off, pay_off, len(payload), 0, 0)
        rsrc[pay_off : pay_off + len(payload)] = payload

        # COFF relocation: VirtualAddress=entry_off, SymbolTableIndex=0 (.rsrc), Type=ADDR32NB
        relocs.extend(struct.pack("<IIH", entry_off, 0, IMAGE_REL_AMD64_ADDR32NB))

    num_relocs = len(leaf_order)
    ptr_raw_data = 20 + 40
    ptr_relocs = ptr_raw_data + len(rsrc)
    ptr_symtab = ptr_relocs + len(relocs)

    coff_hdr = struct.pack(
        "<HHIIIHH",
        IMAGE_FILE_MACHINE_AMD64,  # Machine
        1,                         # NumberOfSections
        0,                         # TimeDateStamp (deterministic)
        ptr_symtab,                # PointerToSymbolTable
        1,                         # NumberOfSymbols
        0,                         # SizeOfOptionalHeader
        0,                         # Characteristics
    )
    sect_hdr = struct.pack(
        "<8sIIIIIIHHI",
        b".rsrc\x00\x00\x00",
        0,                                                   # VirtualSize
        0,                                                   # VirtualAddress
        len(rsrc),                                           # SizeOfRawData
        ptr_raw_data,                                        # PointerToRawData
        ptr_relocs,                                          # PointerToRelocations
        0,                                                   # PointerToLinenumbers
        num_relocs,                                          # NumberOfRelocations
        0,                                                   # NumberOfLinenumbers
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ, # Characteristics
    )
    # Static section symbol `.rsrc` (SectionNumber=1, Type=0, StorageClass=STATIC)
    sym_table = struct.pack("<8sIhHBB", b".rsrc\x00\x00\x00", 0, 1, 0, IMAGE_SYM_CLASS_STATIC, 0)
    string_table = struct.pack("<I", 4)  # Empty string table

    return coff_hdr + sect_hdr + bytes(rsrc) + bytes(relocs) + sym_table + string_table


def generate_syso(repo_root: Path, syso_path: Path) -> Tuple[str, int]:
    """Generate `launcher/tidecast_windows_amd64.syso` from `assets/tidecast.ico` and repo version."""
    ver_str, ver_tuple = read_app_version(repo_root)
    ico_path = repo_root / "assets" / "tidecast.ico"
    frames = load_icon_frames(ico_path)

    resources: Dict[int, Dict[int, Dict[int, bytes]]] = {
        RT_ICON: {idx: {LANG_EN_US: frame.data} for idx, frame in enumerate(frames, start=1)},
        RT_GROUP_ICON: {1: {LANG_EN_US: build_group_icon_blob(frames)}},
        RT_VERSION: {1: {LANG_EN_US: build_version_info_blob(ver_str, ver_tuple)}},
        RT_MANIFEST: {1: {LANG_EN_US: build_manifest_blob(ver_tuple)}},
    }

    syso_bytes = pack_rsrc_coff_amd64(resources)
    syso_path.parent.mkdir(parents=True, exist_ok=True)
    syso_path.write_bytes(syso_bytes)
    return ver_str, len(frames)


def verify_pe_exe(exe_path: Path, expected_version: Optional[str] = None) -> Dict[str, object]:
    """
    Parse a compiled Windows PE32+ executable and verify:
      - MZ + PE signatures, AMD64 machine, PE32+ magic, GUI subsystem (2)
      - `.rsrc` section & DataDirectory[2] mapping
      - RT_ICON, RT_GROUP_ICON, RT_VERSION, RT_MANIFEST payloads intact after linking
    """
    data = exe_path.read_bytes()
    if len(data) < 0x100 or data[:2] != b"MZ":
        raise RuntimeError(f"{exe_path} does not start with MZ DOS header")

    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise RuntimeError(f"Missing PE signature at offset 0x{pe_off:X}")

    coff_off = pe_off + 4
    machine, num_sections, _ts, _sym_ptr, _num_syms, opt_size, _chars = struct.unpack_from("<HHIIIHH", data, coff_off)
    if machine != IMAGE_FILE_MACHINE_AMD64:
        raise RuntimeError(f"Expected AMD64 machine (0x8664), got 0x{machine:04X}")

    opt_off = coff_off + 20
    opt_magic = struct.unpack_from("<H", data, opt_off)[0]
    if opt_magic != PE32PLUS_MAGIC:
        raise RuntimeError(f"Expected PE32+ magic (0x020B), got 0x{opt_magic:04X}")

    subsystem = struct.unpack_from("<H", data, opt_off + 68)[0]
    if subsystem != IMAGE_SUBSYSTEM_WINDOWS_GUI:
        raise RuntimeError(f"Expected Windows GUI subsystem (2), got {subsystem}")

    num_rva_sizes = struct.unpack_from("<I", data, opt_off + 108)[0]
    if num_rva_sizes < 3:
        raise RuntimeError("PE Optional Header missing Resource DataDirectory entry")

    # DataDirectory[2] = IMAGE_DIRECTORY_ENTRY_RESOURCE
    rsrc_dir_rva, rsrc_dir_size = struct.unpack_from("<II", data, opt_off + 112 + 2 * 8)
    if rsrc_dir_rva == 0 or rsrc_dir_size == 0:
        raise RuntimeError("PE has no embedded .rsrc Resource Directory!")

    sect_table_off = opt_off + opt_size
    rsrc_sect = None
    section_names: List[str] = []
    for i in range(num_sections):
        so = sect_table_off + i * 40
        raw_name, vsize, va, raw_size, raw_ptr = struct.unpack_from("<8sIIII", data, so)
        name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="replace")
        section_names.append(name)
        if va <= rsrc_dir_rva < va + max(vsize, raw_size):
            rsrc_sect = (name, va, vsize, raw_ptr, raw_size)

    if rsrc_sect is None:
        raise RuntimeError(f"Could not map Resource Directory RVA 0x{rsrc_dir_rva:X} to a section")

    _sname, rsrc_va, _rsrc_vsize, rsrc_raw_ptr, rsrc_raw_size = rsrc_sect
    rsrc_blob = data[rsrc_raw_ptr : rsrc_raw_ptr + rsrc_raw_size]

    def parse_dir(dir_off: int) -> List[Tuple[int, int]]:
        _c, _ts, _maj, _min, n_named, n_id = struct.unpack_from("<IIHHHH", rsrc_blob, dir_off)
        out = []
        base = dir_off + 16
        for idx in range(n_named + n_id):
            ident, target = struct.unpack_from("<II", rsrc_blob, base + idx * 8)
            out.append((ident, target))
        return out

    extracted: Dict[int, Dict[int, bytes]] = {}
    for rtype, t_off in parse_dir(0):
        if not (t_off & 0x80000000):
            continue
        type_map: Dict[int, bytes] = {}
        for rid, id_off in parse_dir(t_off & 0x7FFFFFFF):
            if not (id_off & 0x80000000):
                continue
            for _lang, data_entry_off in parse_dir(id_off & 0x7FFFFFFF):
                if data_entry_off & 0x80000000:
                    continue
                data_rva, data_size, _cp, _res = struct.unpack_from("<IIII", rsrc_blob, data_entry_off)
                rel_in_rsrc = data_rva - rsrc_va
                if rel_in_rsrc < 0 or rel_in_rsrc + data_size > len(rsrc_blob):
                    raise RuntimeError(
                        f"Resource (type={rtype}, id={rid}) RVA 0x{data_rva:X} outside .rsrc section"
                    )
                type_map[rid] = rsrc_blob[rel_in_rsrc : rel_in_rsrc + data_size]
        extracted[rtype] = type_map

    # Verify RT_ICON + RT_GROUP_ICON
    if RT_ICON not in extracted or RT_GROUP_ICON not in extracted or 1 not in extracted[RT_GROUP_ICON]:
        raise RuntimeError("Missing RT_ICON or RT_GROUP_ICON in linked PE .rsrc")

    grp = extracted[RT_GROUP_ICON][1]
    g_res, g_type, g_count = struct.unpack_from("<HHH", grp, 0)
    if g_res != 0 or g_type != 1 or g_count == 0:
        raise RuntimeError(f"Invalid RT_GROUP_ICON header: ({g_res}, {g_type}, {g_count})")

    icon_sizes: List[str] = []
    for i in range(g_count):
        bw, bh, _cc, _r, planes, bpp, sz, nid = struct.unpack_from("<BBBBHHIH", grp, 6 + i * 14)
        w = bw if bw != 0 else 256
        h = bh if bh != 0 else 256
        if nid not in extracted[RT_ICON]:
            raise RuntimeError(f"RT_GROUP_ICON references missing RT_ICON id={nid}")
        icon_bytes = extracted[RT_ICON][nid]
        if len(icon_bytes) != sz:
            raise RuntimeError(f"RT_ICON id={nid} byte size mismatch: {len(icon_bytes)} != {sz}")
        if planes != 1 or bpp != 32:
            raise RuntimeError(f"RT_ICON id={nid} unexpected planes/bpp: {planes}/{bpp}")
        if icon_bytes.startswith(PNG_MAGIC):
            icon_sizes.append(f"{w}x{h}:PNG")
        else:
            bi_size, bi_w, bi_h, bi_planes, bi_bpp = struct.unpack_from("<IiiHH", icon_bytes, 0)
            if bi_size != 40 or bi_w != w or bi_h != h * 2 or bi_planes != 1 or bi_bpp != 32:
                raise RuntimeError(
                    f"RT_ICON id={nid} invalid DIB header: size={bi_size} {bi_w}x{bi_h} planes={bi_planes} bpp={bi_bpp}"
                )
            icon_sizes.append(f"{w}x{h}:DIB32")

    # Verify RT_VERSION (strict Win32 VS_VERSIONINFO tree walk + 4-byte alignment check)
    if RT_VERSION not in extracted or 1 not in extracted[RT_VERSION]:
        raise RuntimeError("Missing RT_VERSION (16) in linked PE .rsrc")
    ver_blob = extracted[RT_VERSION][1]

    def parse_ver_node(buf: bytes, off: int) -> Tuple[str, int, object, List[object], int]:
        if off + 6 > len(buf):
            raise RuntimeError(f"Truncated VS_VERSIONINFO node at offset {off}")
        wlen, wvlen, wtype = struct.unpack_from("<HHH", buf, off)
        end = off + wlen
        if wlen < 6 or end > len(buf):
            raise RuntimeError(f"Invalid VS_VERSIONINFO node length {wlen} at offset {off}")
        pos = off + 6
        k_start = pos
        while pos + 2 <= end and buf[pos : pos + 2] != b"\x00\x00":
            pos += 2
        if pos + 2 > end:
            raise RuntimeError(f"Unterminated UTF-16 key in VS_VERSIONINFO at offset {off}")
        key = buf[k_start:pos].decode("utf-16-le")
        pos = (pos + 2 + 3) & ~3
        val: object = None
        if wvlen > 0:
            byte_len = wvlen * 2 if wtype == 1 else wvlen
            if pos + byte_len > end:
                raise RuntimeError(f"VS_VERSIONINFO value overflow for key {key!r}")
            raw_val = buf[pos : pos + byte_len]
            val = raw_val.decode("utf-16-le").rstrip("\x00") if wtype == 1 else raw_val
            pos += byte_len
        pos = (pos + 3) & ~3
        children = []
        while pos < end:
            child = parse_ver_node(buf, pos)
            children.append(child)
            pos = (child[4] + 3) & ~3
        return key, wtype, val, children, end

    root_key, _rt, fixed_raw, root_children, root_end = parse_ver_node(ver_blob, 0)
    if root_key != "VS_VERSION_INFO" or root_end != len(ver_blob):
        raise RuntimeError(f"Invalid VS_VERSION_INFO root ({root_key!r}, end={root_end}/{len(ver_blob)})")
    if not isinstance(fixed_raw, bytes) or len(fixed_raw) < 52:
        raise RuntimeError("Missing or short VS_FIXEDFILEINFO block")
    sig, _sv, fms, fls = struct.unpack_from("<4I", fixed_raw, 0)
    if sig != 0xFEEF04BD:
        raise RuntimeError(f"Invalid VS_FIXEDFILEINFO signature: 0x{sig:08X}")
    pe_file_ver = f"{fms >> 16}.{fms & 0xFFFF}.{fls >> 16}.{fls & 0xFFFF}"
    if expected_version:
        exp_nums = [int(x) for x in re.findall(r"\d+", expected_version.split("-", 1)[0])]
        while len(exp_nums) < 4:
            exp_nums.append(0)
        exp_4 = ".".join(str(x) for x in exp_nums[:4])
        if pe_file_ver != exp_4:
            raise RuntimeError(f"PE FileVersion mismatch: got {pe_file_ver}, expected {exp_4}")

    str_props: Dict[str, str] = {}
    for c_key, _ct, _cv, c_children, _ce in root_children:
        if c_key == "StringFileInfo":
            for _tk, _tt, _tv, t_children, _te in c_children:
                for sk, _st, sv, _sc, _se in t_children:
                    if isinstance(sv, str):
                        str_props[sk] = sv
    if str_props.get("OriginalFilename") != "tidecast.exe" or str_props.get("ProductName") != "tidecast.":
        raise RuntimeError(f"Unexpected VS_VERSIONINFO strings: {str_props}")

    # Verify RT_MANIFEST
    if RT_MANIFEST not in extracted or 1 not in extracted[RT_MANIFEST]:
        raise RuntimeError("Missing RT_MANIFEST (24) in linked PE .rsrc")
    manifest_text = extracted[RT_MANIFEST][1].decode("utf-8")
    ET.fromstring(manifest_text)
    if "PerMonitorV2" not in manifest_text or "asInvoker" not in manifest_text:
        raise RuntimeError("RT_MANIFEST missing PerMonitorV2 or asInvoker settings")

    return {
        "path": str(exe_path),
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "machine": "AMD64 (0x8664)",
        "subsystem": "Windows GUI (2)",
        "sections": section_names,
        "rsrc_rva": f"0x{rsrc_dir_rva:X}",
        "rsrc_size": rsrc_dir_size,
        "icons": icon_sizes,
        "pe_file_version": pe_file_ver,
        "manifest_dpi": "PerMonitorV2",
    }


def build_exe(repo_root: Path, output_path: Path, skip_zip: bool = False) -> Dict[str, object]:
    launcher_dir = repo_root / "launcher"
    zip_path = launcher_dir / "tidecast_app.zip"
    syso_path = launcher_dir / "tidecast_windows_amd64.syso"

    ver_str, _ = read_app_version(repo_root)
    if not skip_zip:
        file_count, zip_hash = build_app_zip(repo_root, zip_path)
        print(f"[build_exe] Packaged {file_count} files into {zip_path} (v{ver_str}, sha256:{zip_hash})")

    syso_ver, icon_count = generate_syso(repo_root, syso_path)
    print(f"[build_exe] Generated {syso_path} ({syso_path.stat().st_size:,} bytes, {icon_count} icon frames, v{syso_ver})")

    env = os.environ.copy()
    env["GOOS"] = "windows"
    env["GOARCH"] = "amd64"
    env["CGO_ENABLED"] = "0"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "go",
        "build",
        "-trimpath",
        "-ldflags=-H windowsgui -s -w",
        "-o",
        str(output_path),
        ".",
    ]
    print(f"[build_exe] Cross-compiling: GOOS=windows GOARCH=amd64 {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(launcher_dir), env=env, check=True)

    info = verify_pe_exe(output_path, expected_version=ver_str)
    print(
        f"[build_exe] Verified PE: {info['path']} ({info['size_bytes']:,} bytes) | "
        f"{info['machine']} | {info['subsystem']} | .rsrc {info['rsrc_rva']} ({info['rsrc_size']:,} B) | "
        f"FileVersion={info['pe_file_version']} | DPI={info['manifest_dpi']}"
    )
    print(f"[build_exe] Embedded icons ({len(info['icons'])}): {', '.join(info['icons'])}")
    print(f"[build_exe] SHA-256: {info['sha256']}")
    return info


def main(argv: Optional[List[str]] = None) -> int:
    launcher_dir = Path(__file__).resolve().parent
    repo_root = launcher_dir.parent

    parser = argparse.ArgumentParser(description="Build & verify standalone Windows tidecast.exe")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=repo_root / "tidecast.exe",
        help="Output path for tidecast.exe (default: <repo>/tidecast.exe)",
    )
    parser.add_argument(
        "--syso-only",
        action="store_true",
        help="Only regenerate launcher/tidecast_windows_amd64.syso without compiling .exe",
    )
    parser.add_argument(
        "--verify-only",
        type=Path,
        default=None,
        help="Verify an existing Windows .exe PE header and embedded resources",
    )
    parser.add_argument(
        "--skip-zip",
        action="store_true",
        help="Skip rebuilding launcher/tidecast_app.zip before go build",
    )
    args = parser.parse_args(argv)

    if args.verify_only is not None:
        info = verify_pe_exe(args.verify_only.resolve())
        for k, v in info.items():
            print(f"  {k}: {v}")
        return 0

    if args.syso_only:
        syso_path = launcher_dir / "tidecast_windows_amd64.syso"
        ver_str, icon_count = generate_syso(repo_root, syso_path)
        print(f"[build_exe] Generated {syso_path} ({syso_path.stat().st_size:,} bytes, {icon_count} icon frames, v{ver_str})")
        return 0

    build_exe(repo_root, args.output.resolve(), skip_zip=args.skip_zip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
