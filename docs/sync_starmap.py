#!/usr/bin/env python3
"""Zero-drift synchronizer and validator for Star Physics maps and Starmap Quest.

Validates 1:1 parity between live headers/Makefile and API_MAP.md / CODE_MAP.md,
then deterministically regenerates the embedded CATALOG and count chrome in docs/index.html.

Usage:
    python3 docs/sync_starmap.py          # Validate maps and update docs/index.html
    python3 docs/sync_starmap.py --check  # Fail non-zero if any map or docs/index.html drifted
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Dict, List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def read_lines(rel_path: str) -> List[str]:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8").splitlines()


def split_md_row(line: str) -> List[str]:
    """Split a Markdown table row on unescaped '|' outside inline backtick spans."""
    s = line.strip()
    if not s.startswith("|"):
        return []
    cells: List[str] = []
    buf: List[str] = []
    in_code = False
    i, n = 1, len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n and s[i + 1] == "|" and not in_code:
            buf.append("|")
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
            buf.append(ch)
            i += 1
            continue
        if ch == "|" and not in_code:
            cells.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        cells.append(tail)
    return cells


def is_md_separator(cells: List[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in cells)


def strip_backticks(s: str) -> str:
    s = s.strip()
    return s[1:-1] if len(s) >= 2 and s[0] == "`" and s[-1] == "`" else s


def make_snippet(cache: Dict[str, List[str]], rel_path: str, line: int) -> Dict[str, object]:
    lines = cache.setdefault(rel_path, read_lines(rel_path))
    start = max(1, line - 1)
    return {"start": start, "lines": lines[start - 1 : min(len(lines), start + 6)]}


def route_step(district: str, file: str, line: int, label: str, turn: str) -> Dict[str, object]:
    return {"district": district, "file": file, "line": line, "label": label, "turn": turn}


def make_item(
    cache: Dict[str, List[str]],
    *,
    item_id: str,
    name: str,
    map_kind: str,
    district: str,
    kind: str,
    tier: str,
    file: str,
    line: int,
    sig: str,
    desc: str,
    shape: str,
    test_cmd: str,
    test_file: str,
    route: List[Dict[str, object]],
) -> Dict[str, object]:
    return {
        "id": item_id,
        "name": name,
        "map": map_kind,
        "district": district,
        "kind": kind,
        "tier": tier,
        "file": file,
        "line": line,
        "sig": sig,
        "desc": desc,
        "shape": shape,
        "testCmd": test_cmd,
        "testFile": test_file,
        "route": route,
        "snippet": make_snippet(cache, file, line),
    }


def normalize_sig(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip())
    s = re.sub(r"\s*\(\s*", "(", s)
    s = re.sub(r"\s*\)\s*", ")", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return s[:-1].strip() if s.endswith(";") else s


def parse_c_decls(rel_path: str, prefix: str) -> List[Tuple[str, int, str]]:
    lines = read_lines(rel_path)
    out: List[Tuple[str, int, str]] = []
    pat = re.compile(
        r"^(?:(?:const|unsigned|signed|struct|enum|static|inline)\s+)*"
        r"(?:__fp16|[A-Za-z_][A-Za-z0-9_]*)\s*\*?\s*("
        + re.escape(prefix)
        + r"[A-Za-z0-9_]+)\s*\("
    )
    i, n = 0, len(lines)
    while i < n:
        s = lines[i].strip()
        m = pat.match(s)
        if m:
            sym, start_ln = m.group(1), i + 1
            chunk = [s]
            while ";" not in lines[i] and i + 1 < n:
                i += 1
                chunk.append(lines[i].strip())
            out.append((sym, start_ln, normalize_sig(" ".join(chunk))))
        i += 1
    return out


def parse_public_types(rel_path: str) -> List[Tuple[str, int, str]]:
    lines = read_lines(rel_path)
    out: List[Tuple[str, int, str]] = []
    i, n = 0, len(lines)
    while i < n:
        s = lines[i].strip()
        m_opaque = re.match(r"^typedef\s+struct\s+(SP[A-Za-z0-9_]+)\s+\1\s*;", s)
        if m_opaque:
            name = m_opaque.group(1)
            out.append((name, i + 1, f"typedef {name}"))
        elif re.match(r"^typedef\s+(struct|enum)\s*\{", s):
            start_ln = i + 1
            while i < n:
                m_end = re.match(r"^\}\s*(SP[A-Za-z0-9_]+)\s*;", lines[i].strip())
                if m_end:
                    name = m_end.group(1)
                    out.append((name, start_ln, f"typedef {name}"))
                    break
                i += 1
        i += 1
    return out


def find_def_line(lines: List[str], sym: str, fallback: int = 1) -> int:
    pat_fn = re.compile(
        r"^(?:(?:static|inline|extern)\s+)*(?:(?:const|unsigned|signed|struct|enum)\s+)*"
        r"(?:__fp16|[A-Za-z_][A-Za-z0-9_]*)\s*\*?\s*" + re.escape(sym) + r"\s*\("
    )
    pat_struct = re.compile(r"^\s*(?:typedef\s+)?struct\s+" + re.escape(sym) + r"\b")
    pat_const = re.compile(r"^static\s+const\s+.*\b" + re.escape(sym) + r"\b")
    for idx, raw in enumerate(lines, 1):
        s = raw.strip()
        if pat_struct.match(s) or pat_const.match(s):
            return idx
        if pat_fn.match(s):
            window = " ".join(lines[idx - 1 : min(len(lines), idx + 12)])
            semi, brace = window.find(";"), window.find("{")
            if brace != -1 and (semi == -1 or brace < semi):
                return idx
    return fallback


def find_first_mention(lines: List[str], token: str, fallback: int = 1) -> int:
    pat = re.compile(r"\b" + re.escape(token) + r"\b")
    for idx, raw in enumerate(lines, 1):
        if pat.search(raw):
            return idx
    return fallback


def parse_api_map(rel_path: str) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Dict[str, str]]]:
    section = subsection = ""
    types_map: Dict[str, Dict[str, str]] = {}
    funcs_map: Dict[str, Dict[str, str]] = {}
    for raw in read_lines(rel_path):
        s = raw.strip()
        if s.startswith("## "):
            section, subsection = s[3:].strip(), ""
            continue
        if s.startswith("### "):
            subsection = s[4:].strip()
            continue
        if not s.startswith("|"):
            continue
        cells = split_md_row(s)
        if not cells or is_md_separator(cells) or cells[0] in ("Symbol", "Function", "Constructor", "Tier"):
            continue

        if section.startswith("3.") and len(cells) >= 4:
            sym = strip_backticks(cells[0])
            if sym.startswith("SP"):
                tier = "Experimental / Lab" if ("Experimental" in cells[2] and "Stable" not in cells[2]) else "Stable Core"
                types_map[sym] = {"tier": tier, "desc": f"{cells[1]} · {cells[3]}"}
        elif section.startswith(("4.", "5.", "6.", "7.")):
            m = re.search(r"\b(sp_[A-Za-z0-9_]+)\s*\(", cells[0])
            if not m:
                continue
            tier = "Experimental / Lab" if (section.startswith("6.") and subsection.startswith("6.2")) else "Stable Core"
            desc = f"{cells[1]} · {cells[2]}" if (section.startswith(("4.", "5.")) and len(cells) >= 3) else (cells[1] if len(cells) >= 2 else "")
            funcs_map[m.group(1)] = {"tier": tier, "desc": desc}
    return types_map, funcs_map


def parse_code_map(rel_path: str) -> Dict[str, object]:
    section = subsection = ""
    ctor_to_mil: Dict[str, str] = {}
    ane_funcs: Dict[str, str] = {}
    helpers: List[Tuple[str, str]] = []
    compilers: Dict[str, Dict[str, str]] = {}
    modes: Dict[str, Dict[str, str]] = {}
    shaders: Dict[str, str] = {}
    suites: Dict[str, Dict[str, str]] = {}
    headers = {
        "Path", "Symbol / Construct", "Public Constructor (`include/star_physics.h`)",
        "`ANEBackendOps` Slot", "Function", "Symbol", "Compiler", "Mode ID",
        "Class / Scope", "Shader Pair / Function", "Make Target",
    }
    for raw in read_lines(rel_path):
        s = raw.strip()
        if s.startswith("## "):
            section, subsection = s[3:].strip(), ""
            continue
        if s.startswith("### "):
            subsection = s[4:].strip()
            continue
        if not s.startswith("|"):
            continue
        cells = split_md_row(s)
        if not cells or is_md_separator(cells) or cells[0] in headers:
            continue

        if subsection.startswith("2.2") and len(cells) >= 2:
            pub, mil = strip_backticks(cells[0]), strip_backticks(cells[1])
            if pub.startswith("sp_") and mil.startswith("physics_compile_"):
                ctor_to_mil[pub] = mil
        elif subsection.startswith("3.2") and len(cells) >= 2:
            for sym in re.findall(r"`(ane_[A-Za-z0-9_]+)(?:\([^`]*\))?`", cells[0]):
                ane_funcs[sym] = cells[1]
        elif subsection.startswith("4.1") and len(cells) >= 2:
            m = re.search(r"`([A-Za-z_][A-Za-z0-9_]*)", cells[0])
            if m:
                helpers.append((m.group(1), cells[1]))
        elif section.startswith("4.") and subsection.startswith(("4.2", "4.3", "4.4", "4.5", "4.6", "4.7", "4.8")) and len(cells) >= 3:
            sym = strip_backticks(cells[0])
            if sym.startswith("physics_compile_"):
                compilers[sym] = {"shape": cells[1].replace("`", "").strip(), "desc": cells[2]}
        elif subsection.startswith("5.1") and len(cells) >= 4:
            enum_name = strip_backticks(cells[1])
            if enum_name.startswith("MODE_"):
                modes[enum_name] = {"mode_id": strip_backticks(cells[0]), "kernels": cells[2], "pipelines": cells[3]}
        elif subsection.startswith("5.3") and len(cells) >= 2:
            for sh in re.findall(r"`([A-Za-z0-9_]+(?:VS|FS))`", cells[0]):
                shaders[sh] = cells[1]
        elif section.startswith("6.") and len(cells) >= 3:
            m = re.search(r"`make\s+([A-Za-z0-9_-]+)`", cells[0])
            if m:
                suites[m.group(1)] = {"src": strip_backticks(cells[1]), "desc": cells[2]}

    return {
        "ctor_to_mil": ctor_to_mil, "ane_funcs": ane_funcs, "helpers": helpers,
        "compilers": compilers, "modes": modes, "shaders": shaders, "suites": suites,
    }


def parse_make_suites(rel_path: str) -> List[Tuple[str, int, str, str]]:
    lines = read_lines(rel_path)
    out: List[Tuple[str, int, str, str]] = []
    for idx, raw in enumerate(lines, 1):
        m = re.match(r"^((?:verify(?:-[a-z0-9-]+)?|bench-[a-z0-9-]+)):\s*(.*)$", raw)
        if not m:
            continue
        target, deps = m.group(1), m.group(2)
        m_src = re.search(r"(tests/[A-Za-z0-9_]+\.(?:c|mm))", deps)
        m_bin = re.search(r"(tests/[A-Za-z0-9_]+)(?:\s|$)", deps)
        src = m_src.group(1) if m_src else ""
        binary = m_bin.group(1) if (m_bin and not m_bin.group(1).endswith((".c", ".mm"))) else ""
        for j in range(idx, min(len(lines), idx + 6)):
            rline = lines[j]
            if not rline.startswith("\t"):
                if rline.strip() and not rline.startswith("#"):
                    break
                continue
            if not binary and (mb := re.search(r"\./(tests/[A-Za-z0-9_]+)", rline)):
                binary = mb.group(1)
            if not src and (ms := re.search(r"(tests/[A-Za-z0-9_]+\.(?:c|mm))", rline)):
                src = ms.group(1)
        if not src and binary:
            for ext in (".mm", ".c"):
                if (REPO_ROOT / (binary + ext)).exists():
                    src = binary + ext
                    break
        out.append((target, idx, binary or f"tests/{target}", src))
    return out


def parse_sim_modes(rel_path: str) -> List[Tuple[str, int, int]]:
    out: List[Tuple[str, int, int]] = []
    in_enum = False
    for idx, raw in enumerate(read_lines(rel_path), 1):
        s = raw.strip()
        if s.startswith("enum SimMode"):
            in_enum = True
        elif in_enum:
            if s.startswith("};"):
                break
            if m := re.match(r"^(MODE_[A-Z0-9_]+)\s*=\s*(\d+)", s):
                out.append((m.group(1), idx, int(m.group(2))))
    return out


def parse_shaders(rel_path: str) -> List[Tuple[str, str, int, str]]:
    out: List[Tuple[str, str, int, str]] = []
    for idx, raw in enumerate(read_lines(rel_path), 1):
        if m := re.match(r"^\s*(vertex|fragment)\s+[\w\s\*]+?\s+([A-Za-z0-9_]+)\s*\(", raw):
            out.append((m.group(1), m.group(2), idx, raw.strip().rstrip("{").strip()))
    return out


def pick_test_for_symbol(sym: str, suites: Dict[str, Dict[str, str]]) -> Tuple[str, str]:
    s = sym.lower()
    rules = [
        (("weather_sim", "ecosystem_boids"), "verify-weather-ecosystem"),
        (("character_motion", "combat_dynamics"), "verify-character-combat"),
        (("foliage", "pond", "link_kernels", "aux_output", "ext_input", "compile_mil_ex"), "verify-foliage"),
        (("wet_body", "wet_cloth", "wet_hair", "acoustic"), "verify-wet-hair-audio"),
        (("multigrid", "qtt", "koopman", "parareal", "radiative_gi"), "verify-moonshots"),
        (("continuum", "fracture", "peridynamic", "volumetric_fog", "shockwave_euler"), "verify-real-world-cores"),
        (("double_fp16", "bitonic"), "verify-precision-broadphase"),
        (("bus_", "cmd", "async", "plane_layout", "zero_copy", "cache_stats", "cpu_state_lock"), "verify-zero-cpu"),
        (("xpbd", "ccd", "dynamic_trimesh"), "verify-battlefield"),
        (("vehicle", "joint", "sweep", "neural_sdf"), "verify-flagship"),
        (("particle_stream", "particles_massive", "particles_3d"), "verify-particles"),
        (("trimesh", "tiled"), "verify-trimesh"),
        (("obb",), "verify-obb"),
        (("gameplay", "raycast_spheres", "raycast_batch"), "verify-gameplay"),
        (("nbody", "fluid", "softbody", "ragdoll", "hair_3d", "hair_strands", "particles_65k", "rigid_bodies_3d"), "verify-full"),
        (("wave_tank", "wave_2d", "cloth", "blast", "destruction", "rigid_bodies"), "verify"),
    ]
    for keywords, target in rules:
        if any(k in s for k in keywords) and target in suites:
            return f"make {target}", suites[target]["src"]
    return "make verify-code-tester", suites["verify-code-tester"]["src"]


def collect_repo_files(make_suites: List[Tuple[str, int, str, str]]) -> List[Dict[str, object]]:
    ordered = [
        "README.md", "API_MAP.md", "CODE_MAP.md", "DEVELOPMENT.md", "CREDITS.md",
        "Makefile", "docs/sync_starmap.py",
        "include/star_physics.h", "engine/star_physics.mm",
        "engine/ane_direct.h", "engine/ane_direct.mm",
        "engine/physics_mil_compiler.h", "engine/physics_mil_common.h",
        "engine/physics_mil_classic.mm", "engine/physics_mil_geometry.mm",
        "engine/physics_mil_continuum.mm", "engine/physics_mil_wet_audio.mm",
        "engine/physics_mil_moonshots.mm", "engine/physics_mil_character_combat.mm",
        "engine/physics_mil_weather_ecosystem.mm",
        "app/ANEPhysicsApp.mm", "app/ANEPhysicsShaders.h",
    ]
    for folder in ("include", "engine", "app"):
        for p in sorted((REPO_ROOT / folder).glob("*")):
            rel = p.relative_to(REPO_ROOT).as_posix()
            if p.is_file() and p.suffix in (".h", ".c", ".mm") and rel not in ordered:
                ordered.append(rel)
    for _, _, _, src in make_suites:
        if src and src not in ordered and (REPO_ROOT / src).exists():
            ordered.append(src)
    for p in sorted((REPO_ROOT / "tests").glob("*")):
        rel = p.relative_to(REPO_ROOT).as_posix()
        if p.is_file() and p.suffix in (".c", ".mm") and rel not in ordered:
            ordered.append(rel)
    return [
        {"path": rel, "lines": len((REPO_ROOT / rel).read_text(encoding="utf-8").splitlines())}
        for rel in ordered
        if (REPO_ROOT / rel).exists()
    ]


def build_catalog() -> Tuple[Dict[str, object], List[str]]:
    errors: List[str] = []
    pub_types = parse_public_types("include/star_physics.h")
    pub_funcs = parse_c_decls("include/star_physics.h", "sp_")
    ane_funcs = parse_c_decls("engine/ane_direct.h", "ane_")
    mil_funcs = parse_c_decls("engine/physics_mil_compiler.h", "physics_compile_")
    sim_modes = parse_sim_modes("app/ANEPhysicsApp.mm")
    shaders = parse_shaders("app/ANEPhysicsShaders.h")
    make_suites = parse_make_suites("Makefile")

    api_types, api_funcs = parse_api_map("API_MAP.md")
    cm = parse_code_map("CODE_MAP.md")
    ctor_to_mil: Dict[str, str] = cm["ctor_to_mil"]  # type: ignore[assignment]
    cm_ane: Dict[str, str] = cm["ane_funcs"]  # type: ignore[assignment]
    cm_helpers: List[Tuple[str, str]] = cm["helpers"]  # type: ignore[assignment]
    cm_compilers: Dict[str, Dict[str, str]] = cm["compilers"]  # type: ignore[assignment]
    cm_modes: Dict[str, Dict[str, str]] = cm["modes"]  # type: ignore[assignment]
    cm_shaders: Dict[str, str] = cm["shaders"]  # type: ignore[assignment]
    cm_suites: Dict[str, Dict[str, str]] = cm["suites"]  # type: ignore[assignment]

    def audit(label: str, live: set, mapped: set) -> None:
        if missing := sorted(live - mapped):
            errors.append(f"{label}: missing from map ({len(missing)}): {', '.join(missing)}")
        if extra := sorted(mapped - live):
            errors.append(f"{label}: stale in map ({len(extra)}): {', '.join(extra)}")

    hdr_sp = {n for n, _, _ in pub_funcs}
    hdr_ane = {n for n, _, _ in ane_funcs}
    audit("API_MAP.md Public Types", {n for n, _, _ in pub_types}, set(api_types))
    audit("API_MAP.md Public C11 APIs", hdr_sp, set(api_funcs))
    audit("CODE_MAP.md Internal ANE Runtime", hdr_ane, set(cm_ane))
    audit("CODE_MAP.md MIL 1.3 Compilers", {n for n, _, _ in mil_funcs}, set(cm_compilers))
    audit("CODE_MAP.md Showcase Modes", {n for n, _, _ in sim_modes}, set(cm_modes))
    audit("CODE_MAP.md Metal Shaders", {n for _, n, _, _ in shaders}, set(cm_shaders))
    audit("CODE_MAP.md Verification Suites", {t for t, _, _, _ in make_suites}, set(cm_suites))
    audit("CODE_MAP.md Sec 2.2 sp_create_* mapping", {n for n in hdr_sp if n.startswith("sp_create_")}, set(ctor_to_mil))
    if errors:
        return {}, errors

    mil_files = sorted(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "engine").glob("physics_mil_*.mm"))
    cache: Dict[str, List[str]] = {
        p: read_lines(p)
        for p in [
            "include/star_physics.h", "engine/star_physics.mm", "engine/ane_direct.h",
            "engine/ane_direct.mm", "engine/physics_mil_compiler.h", "engine/physics_mil_common.h",
            "app/ANEPhysicsApp.mm", "app/ANEPhysicsShaders.h", "Makefile",
        ] + mil_files
    }
    sp_mm, ane_mm = cache["engine/star_physics.mm"], cache["engine/ane_direct.mm"]
    common_h, app_mm = cache["engine/physics_mil_common.h"], cache["app/ANEPhysicsApp.mm"]

    vtable_ln = find_def_line(ane_mm, "ANEBackendOps")
    ane_init_ln = find_def_line(ane_mm, "ane_init_runtime")
    ane_compile_ln = find_def_line(ane_mm, "ane_compile_mil")
    ane_compile_ex_ln = find_def_line(ane_mm, "ane_compile_mil_ex", fallback=ane_compile_ln)

    mil_impl: Dict[str, Tuple[str, int]] = {}
    for sym, _, _ in mil_funcs:
        for rel in mil_files:
            if (ln := find_def_line(cache[rel], sym, fallback=0)) > 0:
                mil_impl[sym] = (rel, ln)
                break
        if sym not in mil_impl:
            raise RuntimeError(f"Could not locate implementation for MIL compiler '{sym}'")

    mil_to_ctor = {v: k for k, v in ctor_to_mil.items()}
    sp_hdr_lines = {n: ln for n, ln, _ in pub_funcs}
    items: List[Dict[str, object]] = []

    for name, ln, sig in pub_types:
        meta = api_types[name]
        t_cmd, t_file = pick_test_for_symbol(name, cm_suites)
        items.append(make_item(
            cache, item_id=name, name=name, map_kind="api", district="c11", kind="Public Type",
            tier=meta["tier"], file="include/star_physics.h", line=ln, sig=sig, desc=meta["desc"],
            shape="", test_cmd=t_cmd, test_file=t_file, route=[
                route_step("c11", "include/star_physics.h", ln, f"Public C11 declaration of {name}", "Start on Interstate C11 (Public SDK Ave)"),
                route_step("facade", "engine/star_physics.mm", find_first_mention(sp_mm, name), f"SDK usage / ABI parity for {name}", "Merge right onto Facade Pkwy"),
                route_step("tests", t_file, 1, f"Verify via `{t_cmd}`", "Arrive at Silicon Proving Grounds"),
            ],
        ))

    for name, ln, sig in pub_funcs:
        meta = api_funcs[name]
        t_cmd, t_file = pick_test_for_symbol(name, cm_suites)
        fac_ln = find_def_line(sp_mm, name)
        mil_sym = ctor_to_mil.get(name)
        shape = cm_compilers[mil_sym]["shape"] if mil_sym else ""
        route = [
            route_step("c11", "include/star_physics.h", ln, f"Public C11 ABI declaration `{name}`", "Start on Interstate C11 (Public SDK Ave)"),
            route_step("facade", "engine/star_physics.mm", fac_ln, f"SDK validation & facade `{name}`", "Merge left onto Facade & Bus Pkwy"),
        ]
        if mil_sym:
            mfile, mln = mil_impl[mil_sym]
            uses_ex = ("c_ext" in shape) or ("b_aux" in shape)
            ane_sym, ane_ln = ("ane_compile_mil_ex", ane_compile_ex_ln) if uses_ex else ("ane_compile_mil", ane_compile_ln)
            route.append(route_step("mil", mfile, mln, f"MIL 1.3 compiler `{mil_sym}` ({shape})", "Take Exit 2 into MIL 1.3 Solver District"))
            route.append(route_step("ane", "engine/ane_direct.mm", ane_ln, f"Direct ANE compilation (`{ane_sym}`)", "Keep right through Direct-ANE Express Tunnel"))
        else:
            body = "\n".join(sp_mm[fac_ln - 1 : min(len(sp_mm), fac_ln + 45)])
            m_ane = re.search(r"\b(ane_[A-Za-z0-9_]+)\s*\(", body)
            ane_sym = m_ane.group(1) if (m_ane and m_ane.group(1) in hdr_ane) else "ane_init_runtime"
            ane_ln = find_def_line(ane_mm, ane_sym, fallback=ane_init_ln)
            route.append(route_step("ane", "engine/ane_direct.mm", ane_ln, f"Direct ANE runtime dispatch (`{ane_sym}`)", "Keep right through Direct-ANE Express Tunnel"))
        route.append(route_step("tests", t_file, 1, f"Live silicon verification (`{t_cmd}`)", "Arrive at Silicon Proving Grounds"))
        items.append(make_item(
            cache, item_id=name, name=name, map_kind="api", district="c11", kind="Public C11 API",
            tier=meta["tier"], file="include/star_physics.h", line=ln, sig=sig, desc=meta["desc"],
            shape=shape, test_cmd=t_cmd, test_file=t_file, route=route,
        ))

    for name, hdr_ln, sig in ane_funcs:
        impl_ln = find_def_line(ane_mm, name)
        t_cmd, t_file = pick_test_for_symbol(name, cm_suites)
        items.append(make_item(
            cache, item_id=name, name=name, map_kind="code", district="ane", kind="Internal ANE Runtime",
            tier="Internal-Only", file="engine/ane_direct.mm", line=impl_ln, sig=sig, desc=cm_ane[name],
            shape="", test_cmd=t_cmd, test_file=t_file, route=[
                route_step("ane", "engine/ane_direct.h", hdr_ln, f"Internal runtime declaration `{name}`", "Enter Direct-ANE Express Tunnel (Header)"),
                route_step("ane", "engine/ane_direct.mm", impl_ln, f"Implementation of `{name}`", "Continue straight into engine/ane_direct.mm"),
                route_step("ane", "engine/ane_direct.mm", vtable_ln, "Private framework dispatch boundary (`ANEBackendOps`)", "Pass through ANEBackendOps Toll Booth"),
                route_step("tests", t_file, 1, f"Verify via `{t_cmd}`", "Arrive at Silicon Proving Grounds"),
            ],
        ))

    ct_src = cm_suites["verify-code-tester"]["src"]
    items.append(make_item(
        cache, item_id="ANEBackendOps", name="ANEBackendOps", map_kind="code", district="ane",
        kind="Internal Dispatch Vtable", tier="Internal-Only", file="engine/ane_direct.mm", line=vtable_ln,
        sig="struct ANEBackendOps (12 function slots)",
        desc="Isolates all private AppleNeuralEngine.framework selectors into a single replaceable backend vtable (`g_privateANEBackend`).",
        shape="", test_cmd="make verify-code-tester", test_file=ct_src, route=[
            route_step("ane", "engine/ane_direct.mm", vtable_ln, "12-slot `ANEBackendOps` dispatch vtable", "Enter Direct-ANE Express Tunnel"),
            route_step("ane", "engine/ane_direct.mm", ane_init_ln, "Upfront selector & h16+ generation probe (`ane_init_runtime`)", "Continue to Runtime Init Gate"),
            route_step("tests", ct_src, 1, "Verify via `make verify-code-tester`", "Arrive at Silicon Proving Grounds"),
        ],
    ))

    for sym, desc in cm_helpers:
        ln = find_def_line(common_h, sym, fallback=find_first_mention(common_h, sym))
        items.append(make_item(
            cache, item_id=sym, name=sym, map_kind="code", district="mil", kind="Shared MIL Helper",
            tier="Internal-Only", file="engine/physics_mil_common.h", line=ln,
            sig=common_h[ln - 1].strip().rstrip("{").strip(), desc=desc, shape="",
            test_cmd="make verify-code-tester", test_file=ct_src, route=[
                route_step("mil", "engine/physics_mil_common.h", ln, f"Shared MIL 1.3 helper `{sym}`", "Take Exit 2 into MIL 1.3 Solver District"),
                route_step("tests", ct_src, 1, "Verify via `make verify-code-tester`", "Arrive at Silicon Proving Grounds"),
            ],
        ))

    for sym, _, sig in mil_funcs:
        mfile, mln = mil_impl[sym]
        meta = cm_compilers[sym]
        shape = meta["shape"]
        t_cmd, t_file = pick_test_for_symbol(sym, cm_suites)
        uses_ex = ("c_ext" in shape) or ("b_aux" in shape)
        ane_sym, ane_ln = ("ane_compile_mil_ex", ane_compile_ex_ln) if uses_ex else ("ane_compile_mil", ane_compile_ln)
        route = []
        if (pub := mil_to_ctor.get(sym)) and pub in sp_hdr_lines:
            route.append(route_step("c11", "include/star_physics.h", sp_hdr_lines[pub], f"Public C11 entry point `{pub}`", "Start on Interstate C11 (Public SDK Ave)"))
            route.append(route_step("facade", "engine/star_physics.mm", find_def_line(sp_mm, pub), f"SDK facade wrapper `{pub}`", "Merge left onto Facade Pkwy"))
        route.extend([
            route_step("mil", mfile, mln, f"MIL 1.3 compiler `{sym}` ({shape})", "Take Exit 2 into MIL 1.3 Solver District"),
            route_step("ane", "engine/ane_direct.mm", ane_ln, f"Direct ANE compilation (`{ane_sym}`)", "Keep right through Direct-ANE Express Tunnel"),
            route_step("tests", t_file, 1, f"Live ANE silicon gate (`{t_cmd}`)", "Arrive at Silicon Proving Grounds"),
        ])
        items.append(make_item(
            cache, item_id=sym, name=sym, map_kind="code", district="mil", kind="MIL 1.3 Compiler",
            tier="Internal-Only", file=mfile, line=mln, sig=sig, desc=meta["desc"], shape=shape,
            test_cmd=t_cmd, test_file=t_file, route=route,
        ))

    for enum_name, ln, mode_num in sim_modes:
        meta = cm_modes[enum_name]
        items.append(make_item(
            cache, item_id=enum_name, name=enum_name, map_kind="code", district="app",
            kind=f"Showcase Mode #{mode_num}", tier="Showcase Client", file="app/ANEPhysicsApp.mm", line=ln,
            sig=f"{enum_name} = {mode_num}", desc=f"Kernels: {meta['kernels']} · Pipelines: {meta['pipelines']}",
            shape="", test_cmd="make app", test_file="app/ANEPhysicsApp.mm", route=[
                route_step("app", "app/ANEPhysicsApp.mm", ln, f"Showcase enum `{enum_name} = {mode_num}`", "Take Scenic Overlook Exit (app/ANEPhysicsApp.mm)"),
                route_step("app", "app/ANEPhysicsShaders.h", 1, f"Zero-copy Metal display pipelines ({meta['pipelines']})", "Continue along Metal Shaders Overlook"),
            ],
        ))

    for stage, name, ln, sig in shaders:
        items.append(make_item(
            cache, item_id=name, name=name, map_kind="code", district="app",
            kind=f"Metal {'Vertex' if stage == 'vertex' else 'Fragment'} Shader", tier="Showcase Client",
            file="app/ANEPhysicsShaders.h", line=ln, sig=sig, desc=cm_shaders[name], shape="",
            test_cmd="make app", test_file="app/ANEPhysicsApp.mm", route=[
                route_step("app", "app/ANEPhysicsShaders.h", ln, f"Metal {stage} shader `{name}`", "Take Scenic Overlook Exit (app/ANEPhysicsShaders.h)"),
                route_step("app", "app/ANEPhysicsApp.mm", find_first_mention(app_mm, name), f"Pipeline binding for `{name}` in `ANEPhysicsApp.mm`", "Merge right onto Render Pipeline Setup"),
            ],
        ))

    for target, mk_ln, binary, src in make_suites:
        meta = cm_suites[target]
        src_file = meta["src"] or src
        items.append(make_item(
            cache, item_id=f"make:{target}", name=f"make {target}", map_kind="code", district="tests",
            kind="Silicon Verification Suite", tier="Proving Grounds", file=src_file, line=1,
            sig=f"make {target} -> ./{binary}", desc=meta["desc"], shape="",
            test_cmd=f"make {target}", test_file=src_file, route=[
                route_step("tests", "Makefile", mk_ln, f"Build rule `{target}:` in Makefile", "Enter Silicon Proving Grounds (Makefile)"),
                route_step("tests", src_file, 1, f"Live ANE verification source `{src_file}`", "Arrive at Test Harness"),
            ],
        ))

    counts = {
        "total": len(items),
        "publicApi": len(pub_types) + len(pub_funcs),
        "publicTypes": len(pub_types),
        "publicC11Apis": len(pub_funcs),
        "compilers": len(mil_funcs),
        "shaders": len(shaders),
        "modes": len(sim_modes),
        "tests": len(make_suites),
    }
    return {"counts": counts, "files": collect_repo_files(make_suites), "items": items}, []


def render_starmap_html(existing_html: str, catalog: Dict[str, object]) -> str:
    c: Dict[str, int] = catalog["counts"]  # type: ignore[assignment]
    t, a, m, s, d, v = c["publicTypes"], c["publicC11Apis"], c["compilers"], c["shaders"], c["modes"], c["tests"]
    json_blob = json.dumps(catalog, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")

    rules: List[Tuple[str, str, str, bool]] = [
        ("meta description", r'(<meta name="description" content="[^"]*?covering )\d+ C11 APIs, \d+ MIL 1\.3 ANE compilers, \d+ Metal shaders, and \d+ live silicon test suites\.', rf"\g<1>{a} C11 APIs, {m} MIL 1.3 ANE compilers, {s} Metal shaders, and {v} live silicon test suites.", True),
        ("og:description", r'(<meta property="og:description" content="[^"]*?across )\d+ C11 APIs, \d+ MIL 1\.3 compilers, \d+ Metal shaders, and \d+ silicon suites\.', rf"\g<1>{a} C11 APIs, {m} MIL 1.3 compilers, {s} Metal shaders, and {v} silicon suites.", True),
        ("topbar subtitle", r'(<div class="sub">Turn-by-turn hand-holding directions across )\d+ types · \d+ C11 APIs · \d+ MIL 1\.3 Compilers · \d+ Metal Shaders · \d+ Silicon Suites(</div>)', rf"\g<1>{t} types · {a} C11 APIs · {m} MIL 1.3 Compilers · {s} Metal Shaders · {v} Silicon Suites\2", True),
        ("SVG Interstate C11 sign", r"(\>)\d+ types · \d+ sp_\* exits ↗(</text>)", rf"\g<1>{t} types · {a} sp_* exits ↗\2", True),
        ("SVG MIL District sign", r"(\>)\d+ Physics Compilers(</text>)", rf"\g<1>{m} Physics Compilers\2", True),
        ("SVG Scenic Overlook sign", r"(\>)\d+ Tabs &amp; \d+ Shaders(</text>)", rf"\g<1>{d} Tabs &amp; {s} Shaders\2", True),
        ("SVG Proving Grounds comment", r"(<!-- Street Sign 6: Proving Grounds \()\d+( Verification Suites\) -->)", rf"\g<1>{v}\2", True),
        ("SVG Proving Grounds sign", r"(\>)\d+ silicon suites(</text>)", rf"\g<1>{v} silicon suites\2", True),
        ("CATALOG assignment", r"^const CATALOG = \{[^\n]*\};$", f"const CATALOG = {json_blob};", False),
        ("renderFileTree Docs & Maps filter", r'\["Docs & Maps", f => !f\.path\.includes\("/"\)(?: \|\| f\.path\.startsWith\("docs/"\))?\],', '["Docs & Maps", f => !f.path.includes("/") || f.path.startsWith("docs/")],', False),
        ("renderFileTree Silicon Suites group", r'\["(?:\d+|\$\{CATALOG\.counts\.tests\}) Silicon Suites", f => f\.path\.startsWith\("tests/"\)\],', f'["{v} Silicon Suites", f => f.path.startsWith("tests/")],', False),
        ("local folder picker extensions", r"/\\\.\(h\|c\|mm\|md\|mk(?:\|py)?\)\$\|Makefile\$/i", r"/\.(h|c|mm|md|mk|py)$|Makefile$/i", False),
        ("splash progress text", r'splashLine\.textContent = "Mapping \d+ types · \d+ C11 APIs · \d+ MIL 1\.3 compilers · \d+ Metal shaders…";', f'splashLine.textContent = "Mapping {t} types · {a} C11 APIs · {m} MIL 1.3 compilers · {s} Metal shaders…";', False),
    ]

    html = existing_html
    for label, pattern, repl, use_expand in rules:
        html, n = re.subn(pattern, repl if use_expand else (lambda _m, r=repl: r), html, count=1, flags=re.MULTILINE)
        if n != 1:
            raise RuntimeError(f"Expected 1 match for '{label}' in docs/index.html, got {n}")

    m_check = re.search(r"^const CATALOG = (\{[^\n]*\});$", html, flags=re.MULTILINE)
    if not m_check:
        raise RuntimeError("Rendered docs/index.html is missing a clean single-line CATALOG assignment")
    parsed = json.loads(m_check.group(1).replace("<\\/", "</"))
    if parsed["counts"] != c:
        raise RuntimeError("Rendered CATALOG counts mismatch after round-trip JSON parse")
    return html


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync & validate Star Physics maps and Starmap Quest.")
    parser.add_argument("--check", action="store_true", help="Check zero drift without modifying files.")
    args = parser.parse_args()

    catalog, errors = build_catalog()
    if errors:
        print("MAP DRIFT DETECTED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    html_path = REPO_ROOT / "docs/index.html"
    existing_html = html_path.read_text(encoding="utf-8")
    updated_html = render_starmap_html(existing_html, catalog)
    c = catalog["counts"]
    summary = (
        f"{c['publicTypes']} types, {c['publicC11Apis']} C11 APIs, {c['compilers']} MIL compilers, "
        f"{c['modes']} modes, {c['shaders']} shaders, {c['tests']} suites "
        f"({c['total']} Starmap items across {len(catalog['files'])} files)."
    )

    if args.check:
        if updated_html != existing_html:
            print("STARMAP DRIFT DETECTED: docs/index.html is out of sync. Run `make sync-starmap`.", file=sys.stderr)
            return 1
        print(f"OK (0 drift): {summary}")
        return 0

    if updated_html != existing_html:
        html_path.write_text(updated_html, encoding="utf-8")
        print(f"Updated docs/index.html: {summary}")
    else:
        print(f"docs/index.html already up to date: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
