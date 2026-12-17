"""Shared SVG path manipulation, coordinate scaling, color helpers, and document assembly."""

from __future__ import annotations

import html
import re

_TOKEN_RE = re.compile(
    r"([MmLlHhVvCcSsQqTtAaZz])|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
)

_COMMAND_ARITY: dict[str, int] = {
    "M": 2,
    "m": 2,
    "L": 2,
    "l": 2,
    "T": 2,
    "t": 2,
    "H": 1,
    "h": 1,
    "V": 1,
    "v": 1,
    "C": 6,
    "c": 6,
    "S": 4,
    "s": 4,
    "Q": 4,
    "q": 4,
    "A": 7,
    "a": 7,
    "Z": 0,
    "z": 0,
}


def _fmt(val: float) -> str:
    if abs(val) < 1e-6:
        return "0"
    rounded = round(val, 2)
    if abs(rounded - round(rounded)) < 1e-6:
        return str(int(round(rounded)))
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def transform_path_d(d: str, scale: float = 1.0, tx: float = 0.0, ty: float = 0.0) -> str:
    """Scale coordinates in an SVG path `d` string by `scale` and shift absolute coordinates by `(tx, ty)`."""
    if abs(scale - 1.0) < 1e-7 and abs(tx) < 1e-6 and abs(ty) < 1e-6:
        return d

    tokens = [m.group(0) for m in _TOKEN_RE.finditer(d)]
    if not tokens:
        return d

    out: list[str] = []
    idx = 0
    cmd = ""
    first_command = True

    while idx < len(tokens):
        tok = tokens[idx]
        if tok in _COMMAND_ARITY:
            cmd = tok
            idx += 1
            if cmd in ("Z", "z"):
                out.append(cmd)
                first_command = False
                continue
        elif not cmd:
            break

        arity = _COMMAND_ARITY.get(cmd, 0)
        if arity == 0 or idx + arity > len(tokens):
            break

        nums = [float(tokens[idx + j]) for j in range(arity)]
        idx += arity

        if cmd == "M":
            out.append(f"M{_fmt(nums[0] * scale + tx)} {_fmt(nums[1] * scale + ty)}")
            cmd = "L"
            first_command = False
        elif cmd == "m":
            if first_command:
                out.append(f"m{_fmt(nums[0] * scale + tx)} {_fmt(nums[1] * scale + ty)}")
            else:
                out.append(f"m{_fmt(nums[0] * scale)} {_fmt(nums[1] * scale)}")
            cmd = "l"
            first_command = False
        elif cmd in ("L", "T"):
            out.append(f"{cmd}{_fmt(nums[0] * scale + tx)} {_fmt(nums[1] * scale + ty)}")
            first_command = False
        elif cmd == "H":
            out.append(f"H{_fmt(nums[0] * scale + tx)}")
            first_command = False
        elif cmd == "V":
            out.append(f"V{_fmt(nums[0] * scale + ty)}")
            first_command = False
        elif cmd == "C":
            shifted = [
                nums[0] * scale + tx,
                nums[1] * scale + ty,
                nums[2] * scale + tx,
                nums[3] * scale + ty,
                nums[4] * scale + tx,
                nums[5] * scale + ty,
            ]
            out.append("C" + " ".join(_fmt(v) for v in shifted))
            first_command = False
        elif cmd in ("S", "Q"):
            shifted = [
                nums[0] * scale + tx,
                nums[1] * scale + ty,
                nums[2] * scale + tx,
                nums[3] * scale + ty,
            ]
            out.append(cmd + " ".join(_fmt(v) for v in shifted))
            first_command = False
        elif cmd == "A":
            shifted = [
                nums[0] * scale,
                nums[1] * scale,
                nums[2],
                nums[3],
                nums[4],
                nums[5] * scale + tx,
                nums[6] * scale + ty,
            ]
            out.append("A" + " ".join(_fmt(v) for v in shifted))
            first_command = False
        elif cmd == "a":
            scaled = [
                nums[0] * scale,
                nums[1] * scale,
                nums[2],
                nums[3],
                nums[4],
                nums[5] * scale,
                nums[6] * scale,
            ]
            out.append("a" + " ".join(_fmt(v) for v in scaled))
            first_command = False
        else:
            # Relative commands (l, h, v, c, s, q, t) scale with `scale`
            out.append(cmd + " ".join(_fmt(v * scale) for v in nums))
            first_command = False

    return "".join(out)


def bake_translate_into_path_d(d: str, tx: float, ty: float) -> str:
    """Shift absolute coordinates in an SVG path `d` string by `(tx, ty)`."""
    return transform_path_d(d, scale=1.0, tx=tx, ty=ty)


def is_near_white(color_str: str | None, threshold: int = 244) -> bool:
    """Return True if an SVG color string is near-white (e.g., background)."""
    if not color_str:
        return False
    c = color_str.strip().lower()
    if c in ("white", "#fff", "#ffffff", "none", "transparent"):
        return c in ("white", "#fff", "#ffffff")
    if c.startswith("#"):
        hex_part = c[1:]
        if len(hex_part) == 3:
            hex_part = "".join(ch * 2 for ch in hex_part)
        if len(hex_part) >= 6:
            try:
                r = int(hex_part[0:2], 16)
                g = int(hex_part[2:4], 16)
                b = int(hex_part[4:6], 16)
                return r >= threshold and g >= threshold and b >= threshold
            except ValueError:
                return False
    rgb_match = re.match(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", c)
    if rgb_match:
        r, g, b = (int(rgb_match.group(1)), int(rgb_match.group(2)), int(rgb_match.group(3)))
        return r >= threshold and g >= threshold and b >= threshold
    return False


def build_svg_document(
    width: int,
    height: int,
    path_elements: list[dict[str, str]],
    engine: str,
) -> str:
    """Assemble a clean, standards-compliant SVG 1.1 document string."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'version="1.1" '
            f'width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        f'  <g id="ink-layer" data-engine="{html.escape(engine, quote=True)}">',
    ]

    for attrs in path_elements:
        attr_str = " ".join(
            f'{k}="{html.escape(str(v), quote=True)}"' for k, v in attrs.items() if v != ""
        )
        lines.append(f"    <path {attr_str}/>")

    lines.append("  </g>")
    lines.append("</svg>")
    return "\n".join(lines)
