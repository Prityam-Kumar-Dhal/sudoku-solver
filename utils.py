"""Utility functions for Sudoku grid configuration, symbol mapping, sample puzzles, and HTML rendering."""

from __future__ import annotations

import html
from typing import Dict, List, Optional, Sequence, Set, Tuple

# Supported grid sizes mapped to (box_rows, box_cols).
# Standard square-box sizes are listed first; bonus rectangular-box sizes follow.
STANDARD_GRID_SIZES: Dict[int, Tuple[int, int]] = {
    4: (2, 2),
    9: (3, 3),
    16: (4, 4),
    25: (5, 5),
}

BONUS_GRID_SIZES: Dict[int, Tuple[int, int]] = {
    6: (2, 3),
    8: (2, 4),
    10: (2, 5),
    12: (3, 4),
    15: (3, 5),
    18: (3, 6),
    20: (4, 5),
    24: (4, 6),
}

ALL_GRID_SIZES: Dict[int, Tuple[int, int]] = {
    **STANDARD_GRID_SIZES,
    **BONUS_GRID_SIZES,
}

ORDERED_GRID_SIZES: List[int] = [4, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25]

SUDOKU_TYPES: List[str] = ["Numerical", "Alphabetical", "Alphanumerical"]

_ALPHANUM_POOL: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def get_box_dims(size: int) -> Tuple[int, int]:
    """Return (box_rows, box_cols) for a supported grid size."""
    if size not in ALL_GRID_SIZES:
        raise ValueError(f"Unsupported grid size: {size}")
    return ALL_GRID_SIZES[size]


def format_size_label(size: int) -> str:
    """Human-readable label for a grid size including subgrid dimensions."""
    br, bc = get_box_dims(size)
    tag = " — default" if size == 9 else (" [rectangular]" if size in BONUS_GRID_SIZES else "")
    return f"{size}×{size} ({br}×{bc} boxes){tag}"


def get_default_symbols(sudoku_type: str, size: int) -> List[str]:
    """Return the default ordered list of N valid symbols for the given type and size."""
    if sudoku_type == "Numerical":
        return [str(i) for i in range(1, size + 1)]
    if sudoku_type == "Alphabetical":
        return [chr(ord("A") + i) for i in range(size)]
    if sudoku_type == "Alphanumerical":
        return list(_ALPHANUM_POOL[:size])
    raise ValueError(f"Unknown Sudoku type: {sudoku_type}")


def parse_custom_symbols(raw: str, size: int) -> Tuple[Optional[List[str]], Optional[str]]:
    """Parse a custom symbol string (separated by spaces/commas, or contiguous single chars).

    Returns (symbols, error_message).
    """
    cleaned = raw.strip()
    if not cleaned:
        return None, "Custom symbol string cannot be empty."

    if "," in cleaned:
        tokens = [t.strip().upper() for t in cleaned.split(",") if t.strip()]
    elif any(ch.isspace() for ch in cleaned):
        tokens = [t.strip().upper() for t in cleaned.split() if t.strip()]
    else:
        tokens = [ch.upper() for ch in cleaned]

    if len(tokens) != size:
        return (
            None,
            f"Expected exactly {size} unique symbols for a {size}×{size} grid, got {len(tokens)}.",
        )

    if len(set(tokens)) != len(tokens):
        seen: Set[str] = set()
        dups: List[str] = []
        for t in tokens:
            if t in seen and t not in dups:
                dups.append(t)
            seen.add(t)
        return None, f"Custom symbols must be unique. Duplicate(s): {', '.join(dups)}."

    return tokens, None


def get_symbol_set(
    sudoku_type: str, size: int, custom_symbols_raw: Optional[str] = None
) -> Tuple[List[str], Optional[str]]:
    """Return (symbols, error_message). Falls back to default symbols on custom error."""
    if sudoku_type == "Alphanumerical" and custom_symbols_raw and custom_symbols_raw.strip():
        parsed, err = parse_custom_symbols(custom_symbols_raw, size)
        if err is None and parsed is not None:
            return parsed, None
        return get_default_symbols(sudoku_type, size), err
    return get_default_symbols(sudoku_type, size), None


def normalize_cell_text(value: str, allowed_set: Set[str]) -> str:
    """Normalize a cell entry string. Case-insensitive for alphabetic symbols."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    upper = text.upper()
    if upper in allowed_set:
        return upper
    return upper


def parse_symbol_grid_to_ints(
    symbol_grid: Sequence[Sequence[str]],
    symbols: Sequence[str],
) -> Tuple[List[List[int]], List[Tuple[int, int, str]]]:
    """Convert an N×N string grid to a 1-indexed integer grid (0 = empty).

    Returns (int_grid, invalid_entries) where invalid_entries is a list of (r, c, value).
    """
    sym_to_id = {sym.upper(): idx + 1 for idx, sym in enumerate(symbols)}
    size = len(symbols)
    int_grid: List[List[int]] = [[0] * size for _ in range(size)]
    invalid: List[Tuple[int, int, str]] = []

    for r in range(size):
        row = symbol_grid[r] if r < len(symbol_grid) else []
        for c in range(size):
            raw = str(row[c]).strip() if c < len(row) and row[c] is not None else ""
            if not raw:
                continue
            key = raw.upper()
            if key in sym_to_id:
                int_grid[r][c] = sym_to_id[key]
            else:
                invalid.append((r, c, raw))

    return int_grid, invalid


def ints_to_symbol_grid(
    int_grid: Sequence[Sequence[int]], symbols: Sequence[str]
) -> List[List[str]]:
    """Convert a 1-indexed integer grid back to an N×N string symbol grid."""
    return [["" if v == 0 else symbols[v - 1] for v in row] for row in int_grid]


def empty_symbol_grid(size: int) -> List[List[str]]:
    """Create a blank N×N grid of empty strings."""
    return [["" for _ in range(size)] for _ in range(size)]


# Verified canonical sample puzzles using 1-indexed ints (0 = empty).
_SAMPLE_4X4: List[List[int]] = [
    [0, 0, 3, 0],
    [3, 0, 0, 1],
    [2, 0, 0, 4],
    [0, 1, 0, 0],
]

_SAMPLE_6X6: List[List[int]] = [
    [0, 0, 3, 0, 1, 0],
    [5, 6, 0, 3, 2, 0],
    [0, 5, 4, 2, 0, 3],
    [2, 0, 6, 4, 5, 0],
    [0, 1, 2, 0, 4, 5],
    [0, 4, 0, 1, 0, 0],
]

_SAMPLE_9X9: List[List[int]] = [
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3],
    [4, 0, 0, 8, 0, 3, 0, 0, 1],
    [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 4, 1, 9, 0, 0, 5],
    [0, 0, 0, 0, 8, 0, 0, 7, 9],
]


def _generate_canonical_solved(size: int, box_r: int, box_c: int) -> List[List[int]]:
    """Generate a guaranteed valid solved Sudoku grid for any N = box_r * box_c."""
    def pattern(r: int, c: int) -> int:
        return (box_c * (r % box_r) + r // box_r + c) % size

    return [[pattern(r, c) + 1 for c in range(size)] for r in range(size)]


def _build_permuted_sample(size: int, box_r: int, box_c: int, clue_ratio: float) -> List[List[int]]:
    """Build a deterministic, guaranteed-solvable puzzle for larger / rectangular sizes."""
    import random

    rng = random.Random(202600 + size)
    base = _generate_canonical_solved(size, box_r, box_c)

    # Permute symbols for natural variety
    perm = list(range(1, size + 1))
    rng.shuffle(perm)
    grid = [[perm[v - 1] for v in row] for row in base]

    # Shuffle row bands and rows inside each band
    row_order: List[int] = []
    bands = list(range(box_c))
    rng.shuffle(bands)
    for band in bands:
        rows = [band * box_r + i for i in range(box_r)]
        rng.shuffle(rows)
        row_order.extend(rows)

    # Shuffle column stacks and columns inside each stack
    col_order: List[int] = []
    stacks = list(range(box_r))
    rng.shuffle(stacks)
    for stack in stacks:
        cols = [stack * box_c + i for i in range(box_c)]
        rng.shuffle(cols)
        col_order.extend(cols)

    grid = [[grid[r][c] for c in col_order] for r in row_order]

    # Mask cells deterministically, preserving a healthy clue density so large grids solve fast
    total = size * size
    target_clues = max(size, int(round(total * clue_ratio)))
    positions = [(r, c) for r in range(size) for c in range(size)]
    rng.shuffle(positions)
    keep = set(positions[:target_clues])

    return [[grid[r][c] if (r, c) in keep else 0 for c in range(size)] for r in range(size)]


def get_sample_puzzle(size: int, symbols: Sequence[str]) -> List[List[str]]:
    """Return a guaranteed-solvable sample puzzle mapped to the requested symbol set."""
    box_r, box_c = get_box_dims(size)
    if size == 4:
        int_grid = _SAMPLE_4X4
    elif size == 6:
        int_grid = _SAMPLE_6X6
    elif size == 9:
        int_grid = _SAMPLE_9X9
    elif size == 16:
        int_grid = _build_permuted_sample(16, box_r, box_c, clue_ratio=0.58)
    elif size == 25:
        int_grid = _build_permuted_sample(25, box_r, box_c, clue_ratio=0.64)
    else:
        int_grid = _build_permuted_sample(size, box_r, box_c, clue_ratio=0.52)

    return ints_to_symbol_grid(int_grid, symbols)


def parse_bulk_text(
    text: str, size: int, symbols: Sequence[str]
) -> Tuple[Optional[List[List[str]]], Optional[str]]:
    """Parse a pasted multi-line or single-line puzzle string into an N×N symbol grid.

    Supports `.`, `0` (when `0` is not in the symbol set), `_`, or `-` as blank markers.
    When symbols contain multi-character tokens (e.g. Numerical 16×16 `1..16`), rows must
    use whitespace or comma delimiters.
    """
    allowed = {s.upper() for s in symbols}
    has_zero_symbol = "0" in allowed
    has_multi_char = any(len(s) > 1 for s in symbols)
    blank_tokens = {".", "_", "-"} | ({""} if has_zero_symbol else {"0"})

    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None, "Please paste a puzzle before importing."

    grid: List[List[str]] = []
    if len(lines) == 1 and not has_multi_char and "," not in lines[0] and " " not in lines[0]:
        chars = list(lines[0])
        if len(chars) != size * size:
            return (
                None,
                f"Single-line input must have {size * size} characters for {size}×{size}, got {len(chars)}.",
            )
        for r in range(size):
            row: List[str] = []
            for c in range(size):
                ch = chars[r * size + c].upper()
                if ch in blank_tokens:
                    row.append("")
                elif ch in allowed:
                    row.append(ch)
                else:
                    return None, f"Invalid symbol '{ch}' at R{r+1}C{c+1}."
            grid.append(row)
        return grid, None

    if len(lines) != size:
        return None, f"Expected {size} lines for a {size}×{size} grid, got {len(lines)}."

    for r, ln in enumerate(lines):
        if has_multi_char or "," in ln or " " in ln or "\t" in ln:
            raw_tokens = ln.replace(",", " ").split()
        else:
            raw_tokens = list(ln)

        if len(raw_tokens) != size:
            return (
                None,
                f"Row {r + 1} has {len(raw_tokens)} entries; expected {size}.",
            )

        row = []
        for c, tok in enumerate(raw_tokens):
            clean = tok.strip().upper()
            if clean in blank_tokens:
                row.append("")
            elif clean in allowed:
                row.append(clean)
            else:
                return None, f"Invalid symbol '{tok}' at R{r+1}C{c+1}."
        grid.append(row)

    return grid, None


def format_grid_as_text(
    symbol_grid: Sequence[Sequence[str]], box_r: int, box_c: int
) -> str:
    """Format a solved or partial grid as clean ASCII art with subgrid separators."""
    size = len(symbol_grid)
    cell_w = max(1, max((len(str(v)) for row in symbol_grid for v in row), default=1))
    blank = "."

    lines: List[str] = []
    horiz_parts = ["-" * (box_c * (cell_w + 1) + 1) for _ in range(size // box_c)]
    horiz = "+" + "+".join(horiz_parts) + "+"

    for r, row in enumerate(symbol_grid):
        if r % box_r == 0:
            lines.append(horiz)
        parts = []
        for c, val in enumerate(row):
            if c % box_c == 0:
                parts.append("|")
            disp = str(val) if val else blank
            parts.append(disp.rjust(cell_w))
        parts.append("|")
        lines.append(" ".join(parts))
    lines.append(horiz)
    return "\n".join(lines)


def format_grid_as_csv(symbol_grid: Sequence[Sequence[str]]) -> str:
    """Format grid as CSV text."""
    return "\n".join(",".join(str(cell) for cell in row) for row in symbol_grid)


def render_grid_html(
    symbol_grid: Sequence[Sequence[str]],
    box_r: int,
    box_c: int,
    clue_mask: Optional[Sequence[Sequence[bool]]] = None,
    conflict_cells: Optional[Set[Tuple[int, int]]] = None,
    invalid_cells: Optional[Set[Tuple[int, int]]] = None,
    caption: Optional[str] = None,
) -> str:
    """Render an N×N Sudoku grid as crisp, responsive HTML with bold subgrid borders.

    - Original clues: bold primary color with subtle tinted background.
    - Solver-filled symbols: distinct teal accent color.
    - Conflicting cells (rule violations): red highlight.
    - Invalid symbol cells: amber highlight.
    """
    size = len(symbol_grid)
    conflict_cells = conflict_cells or set()
    invalid_cells = invalid_cells or set()

    if size <= 6:
        cell_px, font_px = 50, 22
    elif size <= 9:
        cell_px, font_px = 46, 20
    elif size <= 12:
        cell_px, font_px = 38, 15
    elif size <= 16:
        cell_px, font_px = 32, 13
    elif size <= 20:
        cell_px, font_px = 28, 11
    else:
        cell_px, font_px = 25, 10

    rows_html: List[str] = []
    for r in range(size):
        cells_html: List[str] = []
        for c in range(size):
            val = str(symbol_grid[r][c]) if r < len(symbol_grid) and c < len(symbol_grid[r]) else ""
            is_clue = bool(clue_mask[r][c]) if clue_mask is not None else bool(val)
            is_conflict = (r, c) in conflict_cells
            is_invalid = (r, c) in invalid_cells

            border_top = "3px solid #1E293B" if r % box_r == 0 else "1px solid #CBD5E1"
            border_left = "3px solid #1E293B" if c % box_c == 0 else "1px solid #CBD5E1"
            border_bottom = "3px solid #1E293B" if r == size - 1 else "none"
            border_right = "3px solid #1E293B" if c == size - 1 else "none"

            if is_conflict:
                bg = "#FEE2E2"
                fg = "#B91C1C"
                fw = "800"
                extra = "box-shadow: inset 0 0 0 2px #DC2626;"
                title = f"Conflict at R{r+1}C{c+1}"
            elif is_invalid:
                bg = "#FEF3C7"
                fg = "#B45309"
                fw = "800"
                extra = "box-shadow: inset 0 0 0 2px #D97706;"
                title = f"Invalid symbol at R{r+1}C{c+1}"
            elif val and is_clue:
                bg = "#EEF2FF"
                fg = "#0F172A"
                fw = "800"
                extra = ""
                title = f"Clue at R{r+1}C{c+1}"
            elif val:
                bg = "#FFFFFF"
                fg = "#0D9488"
                fw = "600"
                extra = ""
                title = f"Solved at R{r+1}C{c+1}"
            else:
                # Subtle checkerboard tint on boxes for readability on large grids
                box_parity = ((r // box_r) + (c // box_c)) % 2
                bg = "#F8FAFC" if box_parity == 1 else "#FFFFFF"
                fg = "#94A3B8"
                fw = "400"
                extra = ""
                title = f"Empty R{r+1}C{c+1}"

            safe_val = html.escape(val) if val else "&nbsp;"
            style = (
                f"width:{cell_px}px;height:{cell_px}px;min-width:{cell_px}px;"
                f"text-align:center;vertical-align:middle;"
                f"font-size:{font_px}px;font-weight:{fw};"
                f"color:{fg};background:{bg};"
                f"border-top:{border_top};border-left:{border_left};"
                f"border-bottom:{border_bottom};border-right:{border_right};"
                f"padding:0;margin:0;line-height:1;{extra}"
                f"font-family:'Inter','Segoe UI',system-ui,monospace;"
            )
            cells_html.append(f'<td style="{style}" title="{title}">{safe_val}</td>')
        rows_html.append(f"<tr>{''.join(cells_html)}</tr>")

    caption_html = (
        f'<div style="font-size:12px;color:#34D399;margin-bottom:8px;font-weight:700;'
        f'text-align:center;letter-spacing:0.06em;text-transform:uppercase;'
        f'font-family:\'JetBrains Mono\',ui-monospace,SFMono-Regular,Menlo,monospace;">'
        f'▸ {html.escape(caption)}</div>'
        if caption
        else ""
    )

    return (
        f'<div style="overflow-x:auto;padding:10px 0 12px 0;text-align:center;">'
        f"{caption_html}"
        f'<div style="display:inline-block;background:#FFFFFF;padding:10px;border-radius:14px;'
        f'border:2px solid rgba(255,255,255,0.75);'
        f'box-shadow:0 0 0 2px rgba(34,211,238,0.45), 0 0 32px rgba(236,72,153,0.35), 0 0 48px rgba(139,92,246,0.28), 0 14px 34px rgba(2,6,23,0.45);">'
        f'<table style="border-collapse:collapse;border-spacing:0;margin:0 auto;">'
        f"<tbody>{''.join(rows_html)}</tbody>"
        f"</table></div></div>"
    )
