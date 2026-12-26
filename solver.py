"""High-performance bitmask-based Sudoku solver supporting any N = box_r * box_c.

Features:
- Full pre-check validation across every row, column, and subgrid box with exact conflict reporting.
- Arbitrary-precision Python integer bitmasks (seamlessly supports 4×4, 6×6, 9×9, 16×16, 25×25, etc.).
- Constraint propagation (Naked Singles + Hidden Singles) before every branch.
- Minimum Remaining Values (MRV) heuristic with degree tie-breaking.
- Configurable timeout to prevent hanging on sparse/invalid large grids.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from utils import ints_to_symbol_grid


@dataclass
class Conflict:
    """Describes a duplicate symbol violation in a single unit (row, column, or box)."""

    kind: str  # "row", "col", or "box"
    index_label: str  # e.g. "Row 2", "Column 5", "Box (1, 2)"
    symbol: str
    cells: List[Tuple[int, int]]  # 0-indexed (r, c) coordinates

    def describe(self) -> str:
        coords = ", ".join(f"R{r + 1}C{c + 1}" for r, c in self.cells)
        return f"{self.index_label} contains duplicate '{self.symbol}' at ({coords})"


@dataclass
class SolveResult:
    """Structured outcome returned by solve_sudoku()."""

    status: str  # "solved" | "invalid_input" | "unsolvable" | "timeout"
    grid: Optional[List[List[int]]] = None
    symbol_grid: Optional[List[List[str]]] = None
    conflicts: List[Conflict] = field(default_factory=list)
    conflict_cells: Set[Tuple[int, int]] = field(default_factory=set)
    message: str = ""
    elapsed_ms: float = 0.0
    backtracks: int = 0
    propagated_cells: int = 0
    method: str = "Constraint Propagation (Naked + Hidden Singles) + MRV Backtracking"


def validate_grid(
    int_grid: Sequence[Sequence[int]],
    size: int,
    box_r: int,
    box_c: int,
    symbols: Sequence[str],
) -> Tuple[List[Conflict], Set[Tuple[int, int]]]:
    """Scan every row, column, and subgrid box for duplicate symbols.

    Returns (conflicts, conflict_cells).
    """
    conflicts: List[Conflict] = []
    conflict_cells: Set[Tuple[int, int]] = set()

    # Check rows
    for r in range(size):
        seen: Dict[int, List[Tuple[int, int]]] = {}
        for c in range(size):
            val = int_grid[r][c]
            if val != 0:
                seen.setdefault(val, []).append((r, c))
        for val, cells in seen.items():
            if len(cells) > 1:
                conflicts.append(
                    Conflict(
                        kind="row",
                        index_label=f"Row {r + 1}",
                        symbol=symbols[val - 1],
                        cells=cells,
                    )
                )
                conflict_cells.update(cells)

    # Check columns
    for c in range(size):
        seen = {}
        for r in range(size):
            val = int_grid[r][c]
            if val != 0:
                seen.setdefault(val, []).append((r, c))
        for val, cells in seen.items():
            if len(cells) > 1:
                conflicts.append(
                    Conflict(
                        kind="col",
                        index_label=f"Column {c + 1}",
                        symbol=symbols[val - 1],
                        cells=cells,
                    )
                )
                conflict_cells.update(cells)

    # Check subgrid boxes
    num_box_rows = size // box_r
    num_box_cols = size // box_c
    for br_idx in range(num_box_rows):
        for bc_idx in range(num_box_cols):
            seen = {}
            r_start = br_idx * box_r
            c_start = bc_idx * box_c
            for dr in range(box_r):
                for dc in range(box_c):
                    r = r_start + dr
                    c = c_start + dc
                    val = int_grid[r][c]
                    if val != 0:
                        seen.setdefault(val, []).append((r, c))
            for val, cells in seen.items():
                if len(cells) > 1:
                    conflicts.append(
                        Conflict(
                            kind="box",
                            index_label=f"Box ({br_idx + 1}, {bc_idx + 1})",
                            symbol=symbols[val - 1],
                            cells=cells,
                        )
                    )
                    conflict_cells.update(cells)

    return conflicts, conflict_cells


def is_valid_solution(
    int_grid: Sequence[Sequence[int]], size: int, box_r: int, box_c: int
) -> bool:
    """Verify that every row, column, and box contains 1..size exactly once."""
    full_mask = (1 << size) - 1
    if len(int_grid) != size:
        return False

    for r in range(size):
        mask = 0
        for c in range(size):
            v = int_grid[r][c]
            if v < 1 or v > size:
                return False
            mask |= 1 << (v - 1)
        if mask != full_mask:
            return False

    for c in range(size):
        mask = 0
        for r in range(size):
            mask |= 1 << (int_grid[r][c] - 1)
        if mask != full_mask:
            return False

    for br in range(0, size, box_r):
        for bc in range(0, size, box_c):
            mask = 0
            for dr in range(box_r):
                for dc in range(box_c):
                    mask |= 1 << (int_grid[br + dr][bc + dc] - 1)
            if mask != full_mask:
                return False

    return True


def _build_topology(size: int, box_r: int, box_c: int):
    """Precompute unit and peer structures for O(1) lookup."""
    num_cells = size * size
    cell_row = [i // size for i in range(num_cells)]
    cell_col = [i % size for i in range(num_cells)]
    cell_box = [
        (cell_row[i] // box_r) * (size // box_c) + (cell_col[i] // box_c)
        for i in range(num_cells)
    ]

    units: List[List[int]] = []
    # Rows
    for r in range(size):
        units.append([r * size + c for c in range(size)])
    # Cols
    for c in range(size):
        units.append([r * size + c for r in range(size)])
    # Boxes
    for br in range(0, size, box_r):
        for bc in range(0, size, box_c):
            units.append(
                [(br + dr) * size + (bc + dc) for dr in range(box_r) for dc in range(box_c)]
            )

    peers: List[Tuple[int, ...]] = []
    for i in range(num_cells):
        r, c, b = cell_row[i], cell_col[i], cell_box[i]
        p_set: Set[int] = set()
        p_set.update(units[r])
        p_set.update(units[size + c])
        p_set.update(units[2 * size + b])
        p_set.discard(i)
        peers.append(tuple(p_set))

    return cell_row, cell_col, cell_box, units, peers


class _TimeoutError(Exception):
    """Internal control-flow exception raised when the solver exceeds its deadline."""


def solve_sudoku(
    int_grid: Sequence[Sequence[int]],
    size: int,
    box_r: int,
    box_c: int,
    symbols: Sequence[str],
    timeout_seconds: float = 10.0,
) -> SolveResult:
    """Validate and solve a Sudoku grid using bitmask constraint propagation + MRV search."""
    t_start = time.perf_counter()

    # 1. Pre-check for duplicate rule violations
    conflicts, conflict_cells = validate_grid(int_grid, size, box_r, box_c, symbols)
    if conflicts:
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return SolveResult(
            status="invalid_input",
            conflicts=conflicts,
            conflict_cells=conflict_cells,
            message=(
                f"Unsolvable — Invalid Input: found {len(conflicts)} duplicate rule violation(s)."
            ),
            elapsed_ms=elapsed_ms,
            backtracks=0,
            propagated_cells=0,
            method="Pre-Check Validation",
        )

    # 2. Initialize bitmask state
    num_cells = size * size
    full_mask = (1 << size) - 1
    cell_row, cell_col, cell_box, units, peers = _build_topology(size, box_r, box_c)
    deadline = t_start + max(0.1, float(timeout_seconds))

    row_mask = [0] * size
    col_mask = [0] * size
    box_mask = [0] * size
    board = [0] * num_cells  # 0 = empty, else bitmask (1 << (val - 1))

    for r in range(size):
        for c in range(size):
            val = int_grid[r][c]
            if val != 0:
                bit = 1 << (val - 1)
                idx = r * size + c
                b = cell_box[idx]
                board[idx] = bit
                row_mask[r] |= bit
                col_mask[c] |= bit
                box_mask[b] |= bit

    backtracks = 0
    propagated_cells = 0
    node_counter = 0

    def assign(
        idx: int,
        bit: int,
        b_state: List[int],
        rm: List[int],
        cm: List[int],
        bm: List[int],
    ) -> bool:
        r = cell_row[idx]
        c = cell_col[idx]
        b = cell_box[idx]
        if (rm[r] | cm[c] | bm[b]) & bit:
            return False
        b_state[idx] = bit
        rm[r] |= bit
        cm[c] |= bit
        bm[b] |= bit
        return True

    def propagate(
        b_state: List[int],
        rm: List[int],
        cm: List[int],
        bm: List[int],
    ) -> Tuple[bool, int]:
        """Apply Naked Singles and Hidden Singles elimination until fixpoint."""
        local_filled = 0
        changed = True
        while changed:
            changed = False

            # Naked singles pass
            for idx in range(num_cells):
                if b_state[idx] != 0:
                    continue
                r = cell_row[idx]
                c = cell_col[idx]
                b = cell_box[idx]
                cand = full_mask & ~(rm[r] | cm[c] | bm[b])
                if cand == 0:
                    return False, local_filled
                if cand & (cand - 1) == 0:
                    b_state[idx] = cand
                    rm[r] |= cand
                    cm[c] |= cand
                    bm[b] |= cand
                    local_filled += 1
                    changed = True

            if changed:
                continue

            # Hidden singles pass (only runs when naked singles stalled)
            for unit in units:
                placed_mask = 0
                for idx in unit:
                    placed_mask |= b_state[idx]
                missing = full_mask & ~placed_mask
                if missing == 0:
                    continue

                seen_once = 0
                seen_multi = 0
                pos_of_bit: Dict[int, int] = {}

                for idx in unit:
                    if b_state[idx] != 0:
                        continue
                    r = cell_row[idx]
                    c = cell_col[idx]
                    b = cell_box[idx]
                    cand = full_mask & ~(rm[r] | cm[c] | bm[b])
                    if cand == 0:
                        return False, local_filled
                    seen_multi |= seen_once & cand
                    seen_once |= cand
                    # Track last position for each candidate bit in cand
                    m = cand
                    while m:
                        bit = m & -m
                        m ^= bit
                        if not (seen_multi & bit):
                            pos_of_bit[bit] = idx

                # If any missing symbol has zero candidate cells in this unit -> contradiction
                if (missing & ~seen_once) != 0:
                    return False, local_filled

                # Unique candidates appear in seen_once & ~seen_multi & missing
                unique_bits = missing & seen_once & ~seen_multi
                while unique_bits:
                    bit = unique_bits & -unique_bits
                    unique_bits ^= bit
                    target_idx = pos_of_bit[bit]
                    if b_state[target_idx] == 0:
                        if not assign(target_idx, bit, b_state, rm, cm, bm):
                            return False, local_filled
                        local_filled += 1
                        changed = True
                    elif b_state[target_idx] != bit:
                        return False, local_filled

        return True, local_filled

    def search(
        b_state: List[int],
        rm: List[int],
        cm: List[int],
        bm: List[int],
        is_root: bool = False,
    ) -> Optional[List[int]]:
        nonlocal backtracks, propagated_cells, node_counter

        node_counter += 1
        if (node_counter & 127) == 0 and time.perf_counter() > deadline:
            raise _TimeoutError()

        ok, filled = propagate(b_state, rm, cm, bm)
        if is_root:
            propagated_cells += filled
        if not ok:
            return None

        # Find empty cell with Minimum Remaining Values (MRV), tie-break by degree
        best_idx = -1
        best_cand = 0
        best_count = size + 1
        best_degree = -1

        for idx in range(num_cells):
            if b_state[idx] != 0:
                continue
            r = cell_row[idx]
            c = cell_col[idx]
            b = cell_box[idx]
            cand = full_mask & ~(rm[r] | cm[c] | bm[b])
            cnt = cand.bit_count()
            if cnt == 0:
                return None
            if cnt < best_count:
                best_count = cnt
                best_idx = idx
                best_cand = cand
                best_degree = sum(1 for p in peers[idx] if b_state[p] == 0) if cnt == 2 else -1
                if cnt == 1:
                    break
            elif cnt == best_count and cnt <= 3:
                deg = sum(1 for p in peers[idx] if b_state[p] == 0)
                if deg > best_degree:
                    best_degree = deg
                    best_idx = idx
                    best_cand = cand

        if best_idx == -1:
            return b_state  # Solved!

        # Branch over legal candidates for the MRV cell
        m = best_cand
        while m:
            bit = m & -m
            m ^= bit

            nb = b_state.copy()
            nrm = rm.copy()
            ncm = cm.copy()
            nbm = bm.copy()
            if assign(best_idx, bit, nb, nrm, ncm, nbm):
                result = search(nb, nrm, ncm, nbm, is_root=False)
                if result is not None:
                    return result
            backtracks += 1
            if time.perf_counter() > deadline:
                raise _TimeoutError()

        return None

    try:
        solved_board = search(board, row_mask, col_mask, box_mask, is_root=True)
    except _TimeoutError:
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return SolveResult(
            status="timeout",
            message=(
                f"Solver timed out after {timeout_seconds:.1f}s. "
                "The grid may be extremely sparse, unusually hard, or unsolvable. "
                "Try adding more clues or increasing the solver timeout."
            ),
            elapsed_ms=elapsed_ms,
            backtracks=backtracks,
            propagated_cells=propagated_cells,
            method="Constraint Propagation (Naked + Hidden Singles) + MRV Backtracking",
        )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    if solved_board is None:
        return SolveResult(
            status="unsolvable",
            message="Unsolvable — No valid solution exists for this configuration.",
            elapsed_ms=elapsed_ms,
            backtracks=backtracks,
            propagated_cells=propagated_cells,
            method="Constraint Propagation (Naked + Hidden Singles) + MRV Backtracking",
        )

    # Convert bitmasks back to 1-indexed integers
    solved_ints = [
        [solved_board[r * size + c].bit_length() for c in range(size)]
        for r in range(size)
    ]

    method_used = (
        "Constraint Propagation (Naked + Hidden Singles)"
        if backtracks == 0
        else "Constraint Propagation + MRV Backtracking"
    )

    return SolveResult(
        status="solved",
        grid=solved_ints,
        symbol_grid=ints_to_symbol_grid(solved_ints, symbols),
        message="Puzzle solved successfully!",
        elapsed_ms=elapsed_ms,
        backtracks=backtracks,
        propagated_cells=propagated_cells,
        method=method_used,
    )
