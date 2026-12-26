"""Interactive Multi-Size Sudoku Solver Web Application (Streamlit).

Aesthetic: CSP-Lab / Retro-Modern Math Terminal (`SUDOKU // CSP ENGINE`).
Modes:
- Mode A: Image Upload (OCR Auto-Fill) with OpenCV perspective warp, cell slicing,
  empty-cell filtering, pure-pip EasyOCR, and side-by-side editable verification.
- Mode B: Manual Grid Builder with guided 3-step setup flow (Type -> Size -> Grid & Solve).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Set, Tuple

import pandas as pd
import streamlit as st
from PIL import Image

from ocr_engine import OCRResult, extract_sudoku_from_image, get_ocr_status
from solver import SolveResult, solve_sudoku
from utils import (
    ORDERED_GRID_SIZES,
    SUDOKU_TYPES,
    empty_symbol_grid,
    format_grid_as_csv,
    format_grid_as_text,
    format_size_label,
    get_box_dims,
    get_sample_puzzle,
    get_symbol_set,
    parse_bulk_text,
    parse_symbol_grid_to_ints,
    render_grid_html,
)

# ---------------------------------------------------------------------------
# Page Setup & Nerdy CSP-Lab Theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SUDOKU // CSP Engine",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

  @keyframes aurora-shift {
      0%   { background-position: 0% 50%; }
      50%  { background-position: 100% 50%; }
      100% { background-position: 0% 50%; }
  }

  /* Vibrant multi-color aurora mesh + subtle engineering graph-paper backdrop */
  .stApp {
      background-color: #0F0A28 !important;
      background-image:
          linear-gradient(rgba(255, 255, 255, 0.05) 1px, transparent 1px),
          linear-gradient(90deg, rgba(255, 255, 255, 0.05) 1px, transparent 1px),
          radial-gradient(at 10% 15%, rgba(236, 72, 153, 0.48) 0px, transparent 48%),
          radial-gradient(at 88% 12%, rgba(34, 211, 238, 0.48) 0px, transparent 46%),
          radial-gradient(at 52% 48%, rgba(139, 92, 246, 0.42) 0px, transparent 54%),
          radial-gradient(at 15% 88%, rgba(16, 185, 129, 0.45) 0px, transparent 48%),
          radial-gradient(at 86% 85%, rgba(245, 158, 11, 0.42) 0px, transparent 46%),
          linear-gradient(125deg, #1E1B4B 0%, #312E81 28%, #4C1D95 52%, #0E7490 78%, #065F46 100%) !important;
      background-size: 28px 28px, 28px 28px, 160% 160%, 160% 160%, 160% 160%, 160% 160%, 160% 160%, 240% 240% !important;
      background-attachment: fixed !important;
      animation: aurora-shift 22s ease infinite;
  }

  /* Blend Streamlit top header seamlessly into the colorful background */
  header[data-testid="stHeader"] {
      background: rgba(15, 10, 40, 0.42) !important;
      backdrop-filter: blur(10px) !important;
      border-bottom: 1px solid rgba(255, 255, 255, 0.12) !important;
  }

  .block-container {
      max-width: 1240px;
      padding-top: 4.3rem;
      padding-bottom: 3rem;
      font-family: 'Space Grotesk', system-ui, sans-serif;
  }

  @keyframes term-blink {
      0%, 49% { opacity: 1; }
      50%, 100% { opacity: 0; }
  }
  @keyframes pulse-dot {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.45; transform: scale(0.92); }
  }

  /* Hero Terminal Card */
  .hero-terminal {
      background: linear-gradient(135deg, rgba(15, 12, 41, 0.88) 0%, rgba(49, 46, 129, 0.82) 52%, rgba(15, 118, 110, 0.82) 100%);
      backdrop-filter: blur(14px);
      border: 1px solid rgba(255, 255, 255, 0.25);
      border-radius: 14px;
      overflow: hidden;
      margin-bottom: 1.25rem;
      box-shadow: 0 0 32px rgba(236, 72, 153, 0.22), 0 0 42px rgba(34, 211, 238, 0.18), 0 16px 38px rgba(2, 6, 23, 0.45);
  }
  .hero-rainbow {
      height: 4px;
      width: 100%;
      background: linear-gradient(90deg, #F43F5E 0%, #F59E0B 20%, #10B981 42%, #22D3EE 64%, #A78BFA 84%, #EC4899 100%);
  }
  .hero-chrome {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0.5rem 1rem;
      background: rgba(15, 10, 40, 0.65);
      border-bottom: 1px solid rgba(255, 255, 255, 0.14);
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 0.76rem;
      color: #E2E8F0;
      flex-wrap: wrap;
      gap: 0.5rem;
  }
  .chrome-dots {
      display: inline-flex;
      gap: 6px;
      align-items: center;
  }
  .chrome-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      display: inline-block;
  }
  .hero-body {
      padding: 1.25rem 1.55rem 1.15rem 1.55rem;
  }
  .hero-prompt {
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 0.8rem;
      color: #34D399;
      margin-bottom: 0.35rem;
      letter-spacing: 0.01em;
  }
  .hero-cursor {
      display: inline-block;
      width: 8px;
      height: 14px;
      background: #22D3EE;
      vertical-align: -2px;
      margin-left: 3px;
      animation: term-blink 1.05s steps(1) infinite;
  }
  .hero-title {
      margin: 0;
      font-size: 2rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      background: linear-gradient(90deg, #FDE047 0%, #6EE7B7 32%, #67E8F9 62%, #F472B6 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
      line-height: 1.15;
  }
  .hero-sub {
      margin: 0.4rem 0 0.85rem 0;
      font-size: 0.92rem;
      color: #CBD5E1;
      max-width: 820px;
  }
  .status-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
  }
  .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 0.38rem;
      padding: 0.24rem 0.65rem;
      border-radius: 6px;
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid rgba(148, 163, 184, 0.25);
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 0.72rem;
      font-weight: 600;
      color: #E2E8F0;
      letter-spacing: 0.02em;
  }
  .status-pill.ok {
      border-color: rgba(52, 211, 153, 0.45);
      color: #6EE7B7;
  }
  .status-pill.cyan {
      border-color: rgba(34, 211, 238, 0.4);
      color: #67E8F9;
  }
  .status-pill.violet {
      border-color: rgba(167, 139, 250, 0.45);
      color: #C4B5FD;
  }
  .status-pill.amber {
      border-color: rgba(251, 191, 36, 0.45);
      color: #FCD34D;
  }
  .live-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #10B981;
      display: inline-block;
      box-shadow: 0 0 8px #10B981;
      animation: pulse-dot 2s ease-in-out infinite;
  }

  /* Pipeline Stage Pills */
  .stage-bar {
      display: flex;
      gap: 0.55rem;
      margin: 0.5rem 0 1.05rem 0;
      flex-wrap: wrap;
      align-items: center;
  }
  .stage-pill {
      padding: 0.36rem 0.85rem;
      border-radius: 999px;
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 0.76rem;
      font-weight: 700;
      background: rgba(15, 10, 40, 0.55);
      backdrop-filter: blur(8px);
      color: #F8FAFC;
      border: 1px solid rgba(255, 255, 255, 0.32);
      letter-spacing: 0.03em;
      box-shadow: 0 2px 12px rgba(2, 6, 23, 0.28);
  }
  .stage-pill.p1 { border-color: #F472B6; color: #FBCFE8; }
  .stage-pill.p2 { border-color: #38BDF8; color: #BAE6FD; }
  .stage-pill.p3 { border-color: #34D399; color: #A7F3D0; }
  .stage-arrow {
      color: #FDE68A;
      font-family: 'JetBrains Mono', monospace;
      font-weight: 800;
  }

  /* Section Headings (crisp white on colorful aurora canvas) */
  .step-heading {
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 0.96rem;
      font-weight: 700;
      color: #FFFFFF;
      margin: 1rem 0 0.45rem 0;
      padding: 0.36rem 0.78rem;
      border-left: 4px solid #FDE047;
      background: linear-gradient(90deg, rgba(15, 10, 40, 0.62) 0%, rgba(15, 10, 40, 0.08) 85%);
      backdrop-filter: blur(6px);
      border-radius: 0 8px 8px 0;
      letter-spacing: 0.02em;
      text-shadow: 0 1px 4px rgba(0, 0, 0, 0.35);
  }
  .stage-tag {
      color: #FDE047;
      margin-right: 0.45rem;
      font-weight: 800;
  }

  /* Nerd Spec HUD Bar (Bitmask, Search Space, Units) */
  .spec-hud {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 0.6rem;
      margin: 0.6rem 0 0.8rem 0;
  }
  .spec-tile {
      background: rgba(15, 10, 40, 0.62);
      backdrop-filter: blur(10px);
      border: 1px solid rgba(255, 255, 255, 0.22);
      border-top: 3px solid #22D3EE;
      border-radius: 10px;
      padding: 0.55rem 0.8rem;
      box-shadow: 0 6px 18px rgba(2, 6, 23, 0.28);
  }
  .spec-tile.emerald { border-top-color: #34D399; }
  .spec-tile.violet { border-top-color: #F472B6; }
  .spec-tile.amber { border-top-color: #FBBF24; }
  .spec-k {
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 0.66rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: #E2E8F0;
      opacity: 0.82;
      font-weight: 700;
  }
  .spec-v {
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 0.92rem;
      font-weight: 800;
      color: #FFFFFF;
      margin-top: 2px;
  }

  /* Symbol Keycap Chips */
  .sym-caption {
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 0.78rem;
      color: #F8FAFC;
      opacity: 0.92;
      font-weight: 600;
      margin-top: 0.35rem;
      text-shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
  }
  .sym-chips {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      margin: 0.35rem 0 0.6rem 0;
  }
  .sym-chip {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 28px;
      height: 26px;
      padding: 0 7px;
      border-radius: 6px;
      background: rgba(15, 10, 40, 0.72);
      border: 1px solid rgba(103, 232, 249, 0.55);
      border-bottom: 2px solid #22D3EE;
      color: #67E8F9;
      font-size: 0.78rem;
      font-weight: 700;
      font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .sym-idx {
      color: #F472B6;
      font-size: 0.64rem;
      margin-right: 3px;
      font-weight: 700;
  }

  /* Keep Streamlit labels & text bright on the colorful backdrop */
  .legend-row {
      display: flex;
      flex-wrap: wrap;
      gap: 0.9rem;
      justify-content: center;
      margin: 0.75rem 0 0.35rem 0;
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 0.8rem;
      color: #FFFFFF;
  }
  .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      font-weight: 700;
      padding: 0.25rem 0.68rem;
      border-radius: 999px;
      background: rgba(15, 10, 40, 0.65);
      backdrop-filter: blur(8px);
      border: 1px solid rgba(255, 255, 255, 0.22);
  }
  .legend-swatch {
      width: 15px;
      height: 15px;
      border-radius: 4px;
      display: inline-block;
      border: 1px solid #94A3B8;
  }

  /* Post-Solve Telemetry HUD Cards */
  .telemetry-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(118px, 0.95fr)) minmax(150px, 1.25fr) minmax(215px, 1.65fr);
      gap: 0.6rem;
      margin: 0.7rem 0 0.55rem 0;
      align-items: stretch;
  }
  @media (max-width: 900px) {
      .telemetry-grid {
          grid-template-columns: repeat(2, minmax(140px, 1fr));
      }
      .telemetry-grid .metric-card.wide {
          grid-column: 1 / -1;
      }
  }
  .metric-card {
      display: flex;
      flex-direction: column;
      justify-content: center;
      background: rgba(15, 10, 40, 0.72);
      backdrop-filter: blur(10px);
      border: 1px solid rgba(255, 255, 255, 0.22);
      border-top: 3px solid #34D399;
      border-radius: 10px;
      padding: 0.75rem 0.9rem;
      text-align: center;
      box-shadow: 0 6px 20px rgba(2, 6, 23, 0.32);
      height: 100%;
      box-sizing: border-box;
  }
  .metric-card.c-cyan { border-top-color: #22D3EE; }
  .metric-card.c-pink { border-top-color: #F472B6; }
  .metric-card.c-amber { border-top-color: #FBBF24; }
  .metric-card.c-violet { border-top-color: #A78BFA; }
  .metric-label {
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 0.68rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #94A3B8;
      font-weight: 700;
      white-space: nowrap;
  }
  .metric-value {
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 1.08rem;
      font-weight: 800;
      color: #34D399;
      margin-top: 4px;
      white-space: nowrap;
  }
  .metric-value.cyan { color: #22D3EE; }
  .metric-value.violet { color: #C4B5FD; }
  .metric-value.small-text {
      font-size: 0.82rem;
      line-height: 1.28;
      color: #67E8F9;
      white-space: normal;
      word-break: break-word;
  }

  /* Diagnostic Status Banners */
  .status-banner-error {
      background: rgba(127, 29, 29, 0.22);
      border: 1px solid rgba(248, 113, 113, 0.55);
      border-left: 5px solid #EF4444;
      color: #FEE2E2;
      padding: 0.85rem 1.05rem;
      border-radius: 8px;
      margin: 0.6rem 0;
      font-family: 'Space Grotesk', system-ui, sans-serif;
  }
  .status-banner-error strong { color: #FCA5A5; font-family: 'JetBrains Mono', monospace; }
  .status-banner-warn {
      background: rgba(120, 53, 15, 0.24);
      border: 1px solid rgba(251, 191, 36, 0.5);
      border-left: 5px solid #F59E0B;
      color: #FEF3C7;
      padding: 0.85rem 1.05rem;
      border-radius: 8px;
      margin: 0.6rem 0;
  }
  .status-banner-warn strong { color: #FCD34D; font-family: 'JetBrains Mono', monospace; }
  .status-banner-ok {
      background: linear-gradient(90deg, rgba(6, 78, 59, 0.42) 0%, rgba(15, 23, 42, 0.65) 100%);
      border: 1px solid rgba(52, 211, 153, 0.55);
      border-left: 5px solid #10B981;
      color: #D1FAE5;
      padding: 0.85rem 1.05rem;
      border-radius: 8px;
      margin: 0.6rem 0;
  }
  .status-banner-ok strong { color: #6EE7B7; font-family: 'JetBrains Mono', monospace; }
  .badge-victory {
      display: inline-block;
      margin-left: 0.5rem;
      padding: 0.14rem 0.5rem;
      border-radius: 4px;
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.7rem;
      font-weight: 800;
      background: rgba(34, 211, 238, 0.18);
      border: 1px solid rgba(34, 211, 238, 0.5);
      color: #67E8F9;
      vertical-align: 1px;
  }

  /* Light-theme safety overrides for dark diagnostic banners */
  @media (prefers-color-scheme: light) {
      .status-banner-error { background: #FEF2F2; color: #7F1D1D; }
      .status-banner-error strong { color: #B91C1C; }
      .status-banner-warn { background: #FFFBEB; color: #78350F; }
      .status-banner-warn strong { color: #B45309; }
      .status-banner-ok { background: #ECFDF5; color: #064E3B; }
      .status-banner-ok strong { color: #047857; }
  }

  /* Footer */
  .nerd-footer {
      margin-top: 2.2rem;
      padding-top: 0.9rem;
      border-top: 1px dashed rgba(255, 255, 255, 0.3);
      text-align: center;
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
      font-size: 0.75rem;
      color: #E2E8F0;
      text-shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
  }
  .nerd-footer span { color: #FDE047; font-weight: 800; }

  /* Tabs typography & colorful highlight */
  button[data-baseweb="tab"] p {
      font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace !important;
      font-weight: 700 !important;
      font-size: 0.88rem !important;
      letter-spacing: 0.02em;
      color: #F8FAFC !important;
  }
  div[data-baseweb="tab-highlight"] {
      background: linear-gradient(90deg, #F43F5E, #FDE047, #22D3EE) !important;
      height: 3px !important;
  }
  /* Crisp vibrant gradient primary button */
  button[kind="primary"] {
      background: linear-gradient(90deg, #EC4899 0%, #8B5CF6 50%, #06B6D4 100%) !important;
      border: 1px solid rgba(255, 255, 255, 0.35) !important;
      color: #FFFFFF !important;
      font-weight: 700 !important;
      box-shadow: 0 4px 18px rgba(236, 72, 153, 0.38) !important;
  }
</style>
"""
st.markdown(BASE_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers: Math/CS Complexity Specs & Scoped Grid CSS
# ---------------------------------------------------------------------------
def _format_search_space(size: int) -> str:
    """Format N^(N^2) in crisp scientific notation without integer overflow."""
    cells = size * size
    log10_val = cells * math.log10(size)
    exp = int(math.floor(log10_val))
    mant = 10.0 ** (log10_val - exp)
    return f"~{mant:.2f} × 10^{exp}"


def _render_spec_hud(
    size: int, box_r: int, box_c: int, clue_count: int
) -> None:
    """Render live bitmask, unit constraints, search space, and clue density HUD."""
    total_cells = size * size
    full_mask = (1 << size) - 1
    mask_hex = f"0x{full_mask:X}"
    density_pct = (100.0 * clue_count / total_cells) if total_cells else 0.0
    st.markdown(
        '<div class="spec-hud">'
        f'<div class="spec-tile"><div class="spec-k">Bitmask Width</div>'
        f'<div class="spec-v">{size}-bit ({mask_hex})</div></div>'
        f'<div class="spec-tile emerald"><div class="spec-k">Subgrid Topology</div>'
        f'<div class="spec-v">{box_r}×{box_c} · {3 * size} units</div></div>'
        f'<div class="spec-tile violet"><div class="spec-k">Naive Search Space</div>'
        f'<div class="spec-v">{_format_search_space(size)}</div></div>'
        f'<div class="spec-tile amber"><div class="spec-k">Clue Density</div>'
        f'<div class="spec-v">{clue_count}/{total_cells} ({density_pct:.0f}%)</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )


def _inject_interactive_grid_css(
    prefix: str,
    version: int,
    size: int,
    box_r: int,
    box_c: int,
    invalid_cells: Optional[Set[Tuple[int, int]]] = None,
    conflict_cells: Optional[Set[Tuple[int, int]]] = None,
    compact: bool = False,
) -> None:
    """Inject scoped CSS so an N×N matrix of st.text_input widgets renders with crisp subgrid borders."""
    invalid_cells = invalid_cells or set()
    conflict_cells = conflict_cells or set()

    if size <= 4:
        cell_px, font_px = (54, 22) if not compact else (44, 18)
    elif size <= 6:
        cell_px, font_px = (48, 20) if not compact else (40, 17)
    elif size <= 9:
        cell_px, font_px = (44, 19) if not compact else (36, 15)
    elif size <= 12:
        cell_px, font_px = (38, 15) if not compact else (32, 13)
    elif size <= 16:
        cell_px, font_px = (34, 13) if not compact else (29, 12)
    else:
        cell_px, font_px = (30, 11) if not compact else (26, 10)

    total_w = size * cell_px
    card_w = total_w + 20
    rules: List[str] = [
        f".st-key-{prefix}_scroll {{ overflow-x: auto; padding: 10px 2px 14px 2px; text-align: center; }}",
        f".st-key-{prefix}_inner {{ width: {card_w}px !important; min-width: {card_w}px !important; margin: 0 auto !important; background: #FFFFFF !important; padding: 10px !important; border-radius: 14px !important; border: 2px solid rgba(255, 255, 255, 0.75) !important; box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.45), 0 0 32px rgba(236, 72, 153, 0.35), 0 0 48px rgba(139, 92, 246, 0.28), 0 14px 34px rgba(2, 6, 23, 0.45) !important; box-sizing: border-box !important; gap: 0 !important; row-gap: 0 !important; }}",
        f".st-key-{prefix}_inner div[data-testid='stVerticalBlock'] {{ gap: 0 !important; row-gap: 0 !important; }}",
        f".st-key-{prefix}_inner div[data-testid='stVerticalBlockBorderWrapper'] {{ gap: 0 !important; padding: 0 !important; margin: 0 !important; }}",
        f".st-key-{prefix}_inner div[data-testid='stLayoutWrapper'] {{ margin: 0 !important; padding: 0 !important; line-height: 0 !important; }}",
        f".st-key-{prefix}_inner div[data-testid='element-container'] {{ margin: 0 !important; padding: 0 !important; }}",
        f".st-key-{prefix}_inner div[data-testid='stHorizontalBlock'] {{ gap: 0 !important; row-gap: 0 !important; column-gap: 0 !important; flex-wrap: nowrap !important; width: {total_w}px !important; margin: 0 !important; padding: 0 !important; align-items: stretch !important; }}",
        f".st-key-{prefix}_inner div[data-testid='stColumn'] {{ width: {cell_px}px !important; min-width: {cell_px}px !important; max-width: {cell_px}px !important; flex: 0 0 {cell_px}px !important; padding: 0 !important; margin: 0 !important; gap: 0 !important; }}",
        f".st-key-{prefix}_inner div[data-testid='stColumn'] > div {{ gap: 0 !important; margin: 0 !important; padding: 0 !important; }}",
        f".st-key-{prefix}_inner div[data-testid='stTextInput'] {{ margin: 0 !important; padding: 0 !important; height: {cell_px}px !important; min-height: {cell_px}px !important; }}",
        f".st-key-{prefix}_inner div[data-testid='stTextInput'] > label {{ display: none !important; }}",
        f".st-key-{prefix}_inner div[data-testid='stTextInputRootElement'] {{ height: {cell_px}px !important; min-height: {cell_px}px !important; margin: 0 !important; padding: 0 !important; }}",
        f".st-key-{prefix}_inner div[data-baseweb='input'] {{ border-radius: 0 !important; border: none !important; box-shadow: none !important; background: transparent !important; width: {cell_px}px !important; height: {cell_px}px !important; min-height: {cell_px}px !important; padding: 0 !important; margin: 0 !important; }}",
        f".st-key-{prefix}_inner div[data-baseweb='base-input'] {{ border-radius: 0 !important; border: none !important; background: transparent !important; width: {cell_px}px !important; height: {cell_px}px !important; padding: 0 !important; margin: 0 !important; }}",
        f".st-key-{prefix}_inner input {{ text-align: center !important; font-family: 'JetBrains Mono', ui-monospace, monospace !important; font-size: {font_px}px !important; font-weight: 700 !important; color: #0F172A !important; -webkit-text-fill-color: #0F172A !important; padding: 0 !important; margin: 0 !important; width: {cell_px}px !important; height: {cell_px}px !important; line-height: {cell_px}px !important; border-radius: 0 !important; background: #FFFFFF !important; border-style: solid !important; border-color: #CBD5E1 !important; border-width: 1px 0 0 1px !important; box-sizing: border-box !important; caret-color: #0D9488 !important; display: block !important; }}",
        f".st-key-{prefix}_inner input:focus {{ background: #CCFBF1 !important; outline: 2px solid #0D9488 !important; outline-offset: -2px !important; z-index: 3 !important; position: relative; }}",
    ]

    # Subtle checkerboard shading per subgrid box for effortless scanning
    for r in range(size):
        for c in range(size):
            if ((r // box_r) + (c // box_c)) % 2 == 1:
                rules.append(
                    f".st-key-{prefix}_v{version}_{r}_{c} input {{ background: #F1F5F9 !important; }}"
                )

    # Thick subgrid and outer borders
    for r in range(size):
        if r % box_r == 0:
            for c in range(size):
                rules.append(
                    f".st-key-{prefix}_v{version}_{r}_{c} input {{ border-top: 3px solid #0F172A !important; }}"
                )
        if r == size - 1:
            for c in range(size):
                rules.append(
                    f".st-key-{prefix}_v{version}_{r}_{c} input {{ border-bottom: 3px solid #0F172A !important; }}"
                )
    for c in range(size):
        if c % box_c == 0:
            for r in range(size):
                rules.append(
                    f".st-key-{prefix}_v{version}_{r}_{c} input {{ border-left: 3px solid #0F172A !important; }}"
                )
        if c == size - 1:
            for r in range(size):
                rules.append(
                    f".st-key-{prefix}_v{version}_{r}_{c} input {{ border-right: 3px solid #0F172A !important; }}"
                )

    # Highlight invalid symbols (amber) and rule conflicts (red)
    for r, c in invalid_cells:
        rules.append(
            f".st-key-{prefix}_v{version}_{r}_{c} input {{ background: #FEF3C7 !important; color: #B45309 !important; -webkit-text-fill-color: #B45309 !important; box-shadow: inset 0 0 0 2px #D97706 !important; }}"
        )
    for r, c in conflict_cells:
        rules.append(
            f".st-key-{prefix}_v{version}_{r}_{c} input {{ background: #FEE2E2 !important; color: #B91C1C !important; -webkit-text-fill-color: #B91C1C !important; box-shadow: inset 0 0 0 2px #DC2626 !important; }}"
        )

    st.markdown(f"<style>{''.join(rules)}</style>", unsafe_allow_html=True)


def _render_symbol_chips(symbols: Sequence[str], sudoku_type: str, size: int) -> None:
    chips = "".join(
        f'<span class="sym-chip" title="Bit {i} (mask 0x{1 << i:X})">'
        f'<span class="sym-idx">{i}:</span>{s}</span>'
        for i, s in enumerate(symbols)
    )
    st.markdown(
        f'<div class="sym-caption">'
        f'// Allowed alphabet [{sudoku_type} · {size}×{size}] — bijective bit-index → symbol mapping:</div>'
        f'<div class="sym-chips">{chips}</div>',
        unsafe_allow_html=True,
    )


def _render_editable_matrix(
    prefix: str,
    version: int,
    grid_data: List[List[str]],
    size: int,
    box_r: int,
    box_c: int,
    symbols: Sequence[str],
    invalid_cells: Optional[Set[Tuple[int, int]]] = None,
    conflict_cells: Optional[Set[Tuple[int, int]]] = None,
    compact: bool = False,
) -> List[List[str]]:
    """Render an interactive bold-bordered N×N input matrix and return current values."""
    _inject_interactive_grid_css(
        prefix=prefix,
        version=version,
        size=size,
        box_r=box_r,
        box_c=box_c,
        invalid_cells=invalid_cells,
        conflict_cells=conflict_cells,
        compact=compact,
    )
    max_len = max(len(s) for s in symbols)
    allowed_set = {s.upper() for s in symbols}
    updated: List[List[str]] = [["" for _ in range(size)] for _ in range(size)]

    with st.container(key=f"{prefix}_scroll"):
        with st.container(key=f"{prefix}_inner"):
            for r in range(size):
                cols = st.columns(size, gap="small")
                for c in range(size):
                    cell_key = f"{prefix}_v{version}_{r}_{c}"
                    default_val = (
                        grid_data[r][c]
                        if r < len(grid_data) and c < len(grid_data[r])
                        else ""
                    )
                    raw = cols[c].text_input(
                        label=f"R{r+1}C{c+1}",
                        value=default_val,
                        max_chars=max_len,
                        key=cell_key,
                        label_visibility="collapsed",
                    )
                    norm = raw.strip().upper() if raw else ""
                    if norm and norm in allowed_set:
                        updated[r][c] = norm
                    else:
                        updated[r][c] = norm
    return updated


def _render_data_editor_matrix(
    prefix: str,
    version: int,
    grid_data: List[List[str]],
    size: int,
    box_r: int,
    box_c: int,
    symbols: Sequence[str],
    invalid_cells: Set[Tuple[int, int]],
    conflict_cells: Set[Tuple[int, int]],
) -> List[List[str]]:
    """Render a high-speed spreadsheet-like editor paired with a bold-bordered subgrid preview."""
    col_names = [f"C{c+1}" for c in range(size)]
    df = pd.DataFrame(grid_data, index=[f"R{r+1}" for r in range(size)], columns=col_names)
    st.caption("Tip: Navigate with arrow keys. Scroll horizontally for wide matrices.")
    edited_df = st.data_editor(
        df,
        key=f"{prefix}_de_v{version}",
        use_container_width=True,
        hide_index=False,
        num_rows="fixed",
        height=min(560, max(240, 38 + size * 28)),
    )
    updated: List[List[str]] = []
    for r in range(size):
        row_vals: List[str] = []
        for c in range(size):
            val = edited_df.iat[r, c]
            if pd.isna(val) or val is None:
                row_vals.append("")
            else:
                row_vals.append(str(val).strip().upper())
        updated.append(row_vals)

    with st.expander("Live Subgrid Border Preview", expanded=(size <= 16)):
        st.markdown(
            render_grid_html(
                updated,
                box_r=box_r,
                box_c=box_c,
                invalid_cells=invalid_cells,
                conflict_cells=conflict_cells,
            ),
            unsafe_allow_html=True,
        )
    return updated


def _validate_and_solve(
    symbol_grid: List[List[str]],
    size: int,
    box_r: int,
    box_c: int,
    symbols: Sequence[str],
    timeout_seconds: float,
) -> Tuple[Optional[SolveResult], List[Tuple[int, int, str]], List[List[bool]]]:
    """Validate symbol entries, check rules, and execute the solver."""
    int_grid, invalid_entries = parse_symbol_grid_to_ints(symbol_grid, symbols)
    clue_mask = [[int_grid[r][c] != 0 for c in range(size)] for r in range(size)]

    if invalid_entries:
        return None, invalid_entries, clue_mask

    result = solve_sudoku(
        int_grid=int_grid,
        size=size,
        box_r=box_r,
        box_c=box_c,
        symbols=symbols,
        timeout_seconds=timeout_seconds,
    )
    return result, [], clue_mask


def _render_solve_output(
    result: Optional[SolveResult],
    invalid_entries: List[Tuple[int, int, str]],
    input_grid: List[List[str]],
    clue_mask: Optional[List[List[bool]]],
    size: int,
    box_r: int,
    box_c: int,
    symbols: Sequence[str],
    mode_tag: str,
) -> None:
    """Render validation errors, unsolvable banners, timeout warnings, or solved grid + telemetry."""
    if invalid_entries:
        invalid_coords = {(r, c) for r, c, _ in invalid_entries}
        details = ", ".join(
            f"R{r+1}C{c+1} ('{val}')" for r, c, val in invalid_entries[:20]
        )
        more = f" (+{len(invalid_entries) - 20} more)" if len(invalid_entries) > 20 else ""
        st.markdown(
            f'<div class="status-banner-warn">'
            f"<strong>[ERR_INVALID_SYMBOL]</strong> {details}{more}<br/>"
            f"Allowed alphabet: <code>{' '.join(symbols)}</code>. "
            f"Fix the amber-highlighted cell(s) and re-run."
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            render_grid_html(
                input_grid,
                box_r=box_r,
                box_c=box_c,
                invalid_cells=invalid_coords,
                caption="DIAGNOSTIC :: Invalid Symbols Flagged in Amber",
            ),
            unsafe_allow_html=True,
        )
        return

    if result is None:
        return

    if result.status == "invalid_input":
        bullets = "".join(
            f"<li><code>[ERR_DUP_{c.kind.upper()}]</code> {c.describe()}</li>"
            for c in result.conflicts
        )
        st.markdown(
            f'<div class="status-banner-error">'
            f"<strong>Unsolvable — Invalid Input</strong><br/>"
            f"Pre-check caught {len(result.conflicts)} duplicate constraint violation(s):"
            f'<ul style="margin:0.45rem 0 0 1.2rem;">{bullets}</ul>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            render_grid_html(
                input_grid,
                box_r=box_r,
                box_c=box_c,
                conflict_cells=result.conflict_cells,
                caption="DIAGNOSTIC :: Conflicting Cells Highlighted in Red",
            ),
            unsafe_allow_html=True,
        )
        return

    if result.status == "unsolvable":
        st.markdown(
            '<div class="status-banner-error">'
            "<strong>Unsolvable — No valid solution exists for this configuration</strong><br/>"
            "<code>[ERR_EMPTY_SET]</code> Zero duplicate clues found, yet constraint propagation "
            "and MRV search exhausted all branches with 0 valid completions."
            "</div>",
            unsafe_allow_html=True,
        )
        _render_metrics(result, size=size, clue_mask=clue_mask)
        return

    if result.status == "timeout":
        st.markdown(
            f'<div class="status-banner-warn">'
            f"<strong>[ERR_TIMEOUT] Solver Timeout Reached</strong><br/>"
            f"{result.message}"
            f"</div>",
            unsafe_allow_html=True,
        )
        _render_metrics(result, size=size, clue_mask=clue_mask)
        return

    # Solved!
    victory_badge = (
        "ZERO-GUESS DEDUCTION" if result.backtracks == 0 else "MRV SEARCH COMPLETE"
    )
    st.markdown(
        f'<div class="status-banner-ok">'
        f"<strong>Puzzle Solved!</strong>"
        f'<span class="badge-victory">{victory_badge}</span><br/>'
        f"All {size}×{size} rows, columns, and {box_r}×{box_c} subgrid boxes passed "
        f"<code>is_valid_solution()</code>."
        f"</div>",
        unsafe_allow_html=True,
    )
    _render_metrics(result, size=size, clue_mask=clue_mask)

    st.markdown(
        '<div class="legend-row">'
        '<span class="legend-item">'
        '<span class="legend-swatch" style="background:#EEF2FF;border-color:#0F172A;"></span>'
        "Original Clue (User / OCR)</span>"
        '<span class="legend-item">'
        '<span class="legend-swatch" style="background:#FFFFFF;border-color:#14B8A6;"></span>'
        '<span style="color:#34D399;">Solver-Filled Symbol</span></span>'
        "</div>",
        unsafe_allow_html=True,
    )

    if result.symbol_grid is not None:
        st.markdown(
            render_grid_html(
                result.symbol_grid,
                box_r=box_r,
                box_c=box_c,
                clue_mask=clue_mask,
                caption=f"SOLVED {size}×{size} MATRIX ({box_r}×{box_c} boxes)",
            ),
            unsafe_allow_html=True,
        )

        # Export + ASCII Terminal Dump
        col_a, col_b, _ = st.columns([1.2, 1.2, 3.6])
        txt_data = format_grid_as_text(result.symbol_grid, box_r, box_c)
        csv_data = format_grid_as_csv(result.symbol_grid)
        col_a.download_button(
            "⬇ Export .TXT",
            data=txt_data,
            file_name=f"sudoku_{size}x{size}_solved.txt",
            mime="text/plain",
            key=f"dl_txt_{mode_tag}_{size}",
        )
        col_b.download_button(
            "⬇ Export .CSV",
            data=csv_data,
            file_name=f"sudoku_{size}x{size}_solved.csv",
            mime="text/csv",
            key=f"dl_csv_{mode_tag}_{size}",
        )
        with st.expander("🖥 ASCII Terminal Dump (Copyable)", expanded=False):
            st.code(txt_data, language="text")


def _render_metrics(
    result: SolveResult, size: int = 9, clue_mask: Optional[List[List[bool]]] = None
) -> None:
    given = sum(sum(1 for x in row if x) for row in clue_mask) if clue_mask else 0
    filled = max(0, size * size - given)
    rate_str = (
        f"{filled / result.elapsed_ms:.1f} c/ms"
        if result.status == "solved" and result.elapsed_ms > 0
        else "—"
    )
    st.markdown(
        '<div class="telemetry-grid">'
        '<div class="metric-card">'
        '<div class="metric-label">⏱ Time Taken</div>'
        f'<div class="metric-value">{result.elapsed_ms:.2f} ms</div>'
        "</div>"
        '<div class="metric-card c-cyan">'
        '<div class="metric-label">↩ Backtracks</div>'
        f'<div class="metric-value cyan">{result.backtracks:,}</div>'
        "</div>"
        '<div class="metric-card c-pink">'
        '<div class="metric-label">⚡ Propagated</div>'
        f'<div class="metric-value violet">{result.propagated_cells:,}</div>'
        "</div>"
        '<div class="metric-card c-amber">'
        '<div class="metric-label">🚀 Solve Rate</div>'
        f'<div class="metric-value">{rate_str}</div>'
        "</div>"
        '<div class="metric-card c-violet wide">'
        '<div class="metric-label">⚙ Solver Method</div>'
        f'<div class="metric-value small-text">{result.method}</div>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def _find_live_cell_issues(
    grid: List[List[str]], symbols: Sequence[str]
) -> Set[Tuple[int, int]]:
    """Return coordinates of cells containing symbols outside the allowed set."""
    allowed = {s.upper() for s in symbols}
    issues: Set[Tuple[int, int]] = set()
    for r, row in enumerate(grid):
        for c, val in enumerate(row):
            if val and val.strip().upper() not in allowed:
                issues.add((r, c))
    return issues


def _count_clues(grid: Sequence[Sequence[str]]) -> int:
    return sum(1 for row in grid for cell in row if str(cell).strip())


# ---------------------------------------------------------------------------
# Session State Defaults
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "manual_type": "Numerical",
        "manual_size": 9,
        "manual_custom_syms": "",
        "manual_grid": empty_symbol_grid(9),
        "manual_version": 0,
        "manual_result": None,
        "manual_invalid": [],
        "manual_clue_mask": None,
        "manual_last_sig": ("Numerical", 9, ""),
        "ocr_type": "Numerical",
        "ocr_size": 9,
        "ocr_custom_syms": "",
        "ocr_grid": empty_symbol_grid(9),
        "ocr_version": 0,
        "ocr_output": None,
        "ocr_result": None,
        "ocr_invalid": [],
        "ocr_clue_mask": None,
        "ocr_tess_path": "",
        "ocr_last_file_sig": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()
_global_ocr = get_ocr_status(st.session_state.ocr_tess_path or None)

# ---------------------------------------------------------------------------
# Hero Terminal Header
# ---------------------------------------------------------------------------
ocr_pill_cls = "ok" if _global_ocr.can_ocr else "amber"
if _global_ocr.active_engine == "pytesseract":
    ocr_pill_txt = "OCR: TESSERACT + CV2"
elif _global_ocr.active_engine == "easyocr":
    ocr_pill_txt = "OCR: EASYOCR + CV2"
else:
    ocr_pill_txt = "OCR: ENGINE MISSING"

st.markdown(
    '<div class="hero-terminal">'
    '<div class="hero-rainbow"></div>'
    '<div class="hero-chrome">'
    '<span class="chrome-dots">'
    '<span class="chrome-dot" style="background:#EF4444;"></span>'
    '<span class="chrome-dot" style="background:#F59E0B;"></span>'
    '<span class="chrome-dot" style="background:#10B981;"></span>'
    '</span>'
    '<span>root@csp-lab:~/sudoku-solver$ python -m streamlit run app.py</span>'
    '<span>PID: 0x2A · UTF-8</span>'
    '</div>'
    '<div class="hero-body">'
    '<div class="hero-prompt">&gt; init_engine --algo=bitmask-mrv --sizes=4..25<span class="hero-cursor"></span></div>'
    '<h1 class="hero-title">SUDOKU // CSP ENGINE</h1>'
    '<p class="hero-sub">'
    'Constraint-Satisfaction Studio for Numerical, Alphabetical &amp; Alphanumerical puzzles. '
    'Powered by arbitrary-precision bitmasks, Naked/Hidden Singles propagation, MRV backtracking, '
    'and an OpenCV + Tesseract/EasyOCR vision pipeline.'
    '</p>'
    '<div class="status-strip">'
    '<span class="status-pill ok"><span class="live-dot"></span> SOLVER: ONLINE</span>'
    '<span class="status-pill cyan">BITMASK: ARBITRARY-PRECISION</span>'
    f'<span class="status-pill {ocr_pill_cls}">{ocr_pill_txt}</span>'
    '<span class="status-pill violet">GRIDS: 4×4 → 25×25 (12 TOPOLOGIES)</span>'
    '</div>'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)

tab_ocr, tab_manual = st.tabs(
    ["📡 [0x0A] Mode A: Image Upload (OCR Auto-Fill)", "⌨️ [0x0B] Mode B: Manual Grid Builder"]
)


# ---------------------------------------------------------------------------
# Mode A: Image Upload (OCR Auto-Fill)
# ---------------------------------------------------------------------------
with tab_ocr:
    st.markdown(
        '<div class="step-heading"><span class="stage-tag">STAGE 01 ::</span>'
        "Upload Sudoku Image &amp; Configure Vision Pipeline</div>",
        unsafe_allow_html=True,
    )

    ocr_c1, ocr_c2, ocr_c3 = st.columns([1.2, 1.4, 1.4])
    with ocr_c1:
        ocr_type = st.selectbox(
            "Sudoku Type",
            options=SUDOKU_TYPES,
            index=SUDOKU_TYPES.index(st.session_state.ocr_type),
            key="ocr_type_select",
        )
        st.session_state.ocr_type = ocr_type
    with ocr_c2:
        ocr_size = st.selectbox(
            "Grid Size (Override)",
            options=ORDERED_GRID_SIZES,
            index=ORDERED_GRID_SIZES.index(st.session_state.ocr_size),
            format_func=format_size_label,
            key="ocr_size_select",
        )
        st.session_state.ocr_size = ocr_size
    with ocr_c3:
        ocr_timeout = st.number_input(
            "Solver Timeout (seconds)",
            min_value=1.0,
            max_value=60.0,
            value=10.0 if ocr_size >= 16 else 5.0,
            step=1.0,
            key="ocr_timeout_input",
        )

    ocr_custom_raw = ""
    if ocr_type == "Alphanumerical":
        ocr_custom_raw = st.text_input(
            "Optional Custom Symbol Set (leave blank for standard 0–9 + A–Z)",
            value=st.session_state.ocr_custom_syms,
            placeholder=f"Exactly {ocr_size} unique symbols, comma/space separated or contiguous",
            key="ocr_custom_syms_input",
        )
        st.session_state.ocr_custom_syms = ocr_custom_raw

    ocr_symbols, ocr_sym_err = get_symbol_set(ocr_type, ocr_size, ocr_custom_raw)
    if ocr_sym_err:
        st.warning(f"Custom symbol error: {ocr_sym_err} Using default symbol mapping instead.")
    _render_symbol_chips(ocr_symbols, ocr_type, ocr_size)

    ocr_box_r, ocr_box_c = get_box_dims(ocr_size)

    with st.expander("⚙ Vision Kernel & OCR Engine Settings", expanded=False):
        custom_tess = st.text_input(
            "Optional Custom Tesseract Binary Path (Windows local dev only; auto-detected on Linux/cloud)",
            value=st.session_state.ocr_tess_path,
            placeholder="Leave blank to use system PATH (or EasyOCR fallback)",
            key="ocr_tess_path_input",
        )
        st.session_state.ocr_tess_path = custom_tess
        status = get_ocr_status(custom_tess or None)
        s1, s2, s3 = st.columns(3)
        s1.markdown(f"**OpenCV:** {'✅ Ready' if status.opencv_available else '❌ Missing'}")
        s2.markdown(
            f"**Tesseract:** {'✅ Ready' if (status.pytesseract_available and status.tesseract_binary) else '— Not found'}"
        )
        s3.markdown(
            f"**EasyOCR Fallback:** {'✅ Ready' if status.easyocr_available else '— Not installed'}"
        )
        if status.active_engine == "pytesseract" and status.tesseract_binary:
            st.caption(f"Active engine: `pytesseract` (`{status.tesseract_binary}`)")
        elif status.active_engine == "easyocr":
            st.caption("Active engine: `easyocr` (fallback; no external binary needed)")
        else:
            st.caption(
                "No OCR engine detected. On Streamlit Community Cloud, `packages.txt` installs "
                "`tesseract-ocr` automatically. Locally, install Tesseract or uncomment `easyocr` in `requirements.txt`."
            )
        inner_crop = st.slider("Cell Inner Border Crop (%)", 5, 22, 11, key="ocr_crop") / 100.0
        ink_thresh = (
            st.slider("Empty-Cell Ink Density Threshold (%)", 0.5, 6.0, 1.5, step=0.25, key="ocr_ink")
            / 100.0
        )
        min_conf = st.slider(
            "EasyOCR Min Confidence (fallback only)", 0.05, 0.80, 0.15, step=0.05, key="ocr_conf"
        )

    status_now = get_ocr_status(st.session_state.ocr_tess_path or None)
    if not status_now.can_ocr:
        st.info(
            "ℹ️ **Image Upload OCR requires OpenCV plus either `tesseract-ocr` (`pytesseract`) or optional `easyocr`.** "
            "On Streamlit Community Cloud, `packages.txt` installs `tesseract-ocr` automatically. "
            "Meanwhile, **Mode B: Manual Grid Builder** works completely out of the box!"
        )

    uploaded_file = st.file_uploader(
        "Drag & drop or browse a Sudoku image (.png, .jpg, .jpeg, .webp)",
        type=["png", "jpg", "jpeg", "webp"],
        key="ocr_uploader",
    )

    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file)
        file_sig = (
            uploaded_file.name,
            uploaded_file.size,
            ocr_size,
            ocr_type,
            tuple(ocr_symbols),
            st.session_state.ocr_tess_path,
            inner_crop,
            ink_thresh,
            min_conf,
        )

        run_btn_col, re_btn_col, _ = st.columns([1.45, 1.45, 3.1])
        run_clicked = run_btn_col.button(
            "🔍 ./detect --ocr", type="primary", key="ocr_run_btn"
        )
        reset_ocr_clicked = re_btn_col.button("↩ Reset Detected Grid", key="ocr_reset_btn")

        if run_clicked or st.session_state.ocr_last_file_sig != file_sig:
            with st.spinner("Running contour detection, perspective warp, and OCR..."):
                ocr_out: OCRResult = extract_sudoku_from_image(
                    pil_image=pil_img,
                    grid_size=ocr_size,
                    box_r=ocr_box_r,
                    box_c=ocr_box_c,
                    symbols=ocr_symbols,
                    custom_tesseract_path=st.session_state.ocr_tess_path or None,
                    inner_crop_frac=inner_crop,
                    ink_density_threshold=ink_thresh,
                    min_confidence=min_conf,
                )
            st.session_state.ocr_output = ocr_out
            st.session_state.ocr_grid = [row[:] for row in ocr_out.grid]
            st.session_state.ocr_version += 1
            st.session_state.ocr_result = None
            st.session_state.ocr_invalid = []
            st.session_state.ocr_clue_mask = None
            st.session_state.ocr_last_file_sig = file_sig
        elif reset_ocr_clicked and st.session_state.ocr_output is not None:
            st.session_state.ocr_grid = [row[:] for row in st.session_state.ocr_output.grid]
            st.session_state.ocr_version += 1
            st.session_state.ocr_result = None
            st.session_state.ocr_invalid = []

        ocr_out = st.session_state.ocr_output
        if ocr_out is not None:
            if ocr_out.error:
                st.warning(ocr_out.error)
            for warn in ocr_out.warnings:
                st.warning(warn)

            if ocr_out.success:
                warp_label = (
                    "4-point perspective warp" if ocr_out.warped_from_contour else "full-frame fallback"
                )
                st.success(
                    f"[OCR_OK] Detected **{ocr_out.detected_clues}** clues · filtered "
                    f"**{ocr_out.blank_cells}** blanks · engine=`{ocr_out.engine_used}` · {warp_label}."
                )

            # Side-by-side Editable Verification Step
            st.markdown(
                '<div class="step-heading"><span class="stage-tag">STAGE 02 ::</span>'
                "Editable Verification — Inspect &amp; Patch OCR Misreads</div>",
                unsafe_allow_html=True,
            )

            left_img_col, right_grid_col = st.columns([1, 1.35], gap="large")
            with left_img_col:
                view_choice = st.radio(
                    "Pipeline Layer",
                    options=[
                        "Warped Grid",
                        "Grid Slice Overlay",
                        "Detected Contour",
                        "Adaptive Threshold",
                        "Original",
                    ],
                    horizontal=True,
                    key="ocr_preview_choice",
                )
                chosen_img = (
                    ocr_out.debug_images.get(view_choice)
                    or ocr_out.warped_image
                    or pil_img
                )
                st.image(chosen_img, use_container_width=True, caption=f"LAYER :: {view_choice}")

            with right_grid_col:
                ocr_grid_state = st.session_state.ocr_grid
                if len(ocr_grid_state) != ocr_size:
                    ocr_grid_state = empty_symbol_grid(ocr_size)
                    st.session_state.ocr_grid = ocr_grid_state

                ocr_invalid_cells = _find_live_cell_issues(ocr_grid_state, ocr_symbols)
                ocr_conflict_cells = (
                    st.session_state.ocr_result.conflict_cells
                    if st.session_state.ocr_result is not None
                    and st.session_state.ocr_result.status == "invalid_input"
                    else set()
                )

                if ocr_size >= 16:
                    ocr_editor_mode = st.radio(
                        "Grid Editor Style",
                        options=["Fast Table Editor", "Bold-Border Cell Grid"],
                        horizontal=True,
                        key="ocr_editor_style",
                    )
                else:
                    ocr_editor_mode = "Bold-Border Cell Grid"

                if ocr_editor_mode == "Fast Table Editor":
                    current_ocr_grid = _render_data_editor_matrix(
                        prefix="ocr",
                        version=st.session_state.ocr_version,
                        grid_data=ocr_grid_state,
                        size=ocr_size,
                        box_r=ocr_box_r,
                        box_c=ocr_box_c,
                        symbols=ocr_symbols,
                        invalid_cells=ocr_invalid_cells,
                        conflict_cells=ocr_conflict_cells,
                    )
                else:
                    current_ocr_grid = _render_editable_matrix(
                        prefix="ocr",
                        version=st.session_state.ocr_version,
                        grid_data=ocr_grid_state,
                        size=ocr_size,
                        box_r=ocr_box_r,
                        box_c=ocr_box_c,
                        symbols=ocr_symbols,
                        invalid_cells=ocr_invalid_cells,
                        conflict_cells=ocr_conflict_cells,
                        compact=True,
                    )
                st.session_state.ocr_grid = current_ocr_grid

                live_bad = _find_live_cell_issues(current_ocr_grid, ocr_symbols)
                if live_bad:
                    st.warning(
                        f"{len(live_bad)} cell(s) contain symbols outside `{', '.join(ocr_symbols)}`."
                    )

                btn_ocr_solve, btn_ocr_clear = st.columns([1.6, 1])
                if btn_ocr_solve.button(
                    "⚡ Apply & Solve",
                    type="primary",
                    use_container_width=True,
                    key="ocr_solve_btn",
                ):
                    res, inv, cmask = _validate_and_solve(
                        symbol_grid=current_ocr_grid,
                        size=ocr_size,
                        box_r=ocr_box_r,
                        box_c=ocr_box_c,
                        symbols=ocr_symbols,
                        timeout_seconds=ocr_timeout,
                    )
                    st.session_state.ocr_result = res
                    st.session_state.ocr_invalid = inv
                    st.session_state.ocr_clue_mask = cmask
                    st.rerun()

                if btn_ocr_clear.button(
                    "🧹 Clear Grid", use_container_width=True, key="ocr_clear_btn"
                ):
                    st.session_state.ocr_grid = empty_symbol_grid(ocr_size)
                    st.session_state.ocr_version += 1
                    st.session_state.ocr_result = None
                    st.session_state.ocr_invalid = []
                    st.session_state.ocr_clue_mask = None
                    st.rerun()

            if st.session_state.ocr_result is not None or st.session_state.ocr_invalid:
                st.divider()
                _render_solve_output(
                    result=st.session_state.ocr_result,
                    invalid_entries=st.session_state.ocr_invalid,
                    input_grid=st.session_state.ocr_grid,
                    clue_mask=st.session_state.ocr_clue_mask,
                    size=ocr_size,
                    box_r=ocr_box_r,
                    box_c=ocr_box_c,
                    symbols=ocr_symbols,
                    mode_tag="ocr",
                )


# ---------------------------------------------------------------------------
# Mode B: Manual Grid Builder (Guided 3-Step Setup Flow)
# ---------------------------------------------------------------------------
with tab_manual:
    st.markdown(
        '<div class="stage-bar">'
        '<span class="stage-pill p1">01 :: ALPHABET</span>'
        '<span class="stage-arrow">──▸</span>'
        '<span class="stage-pill p2">02 :: TOPOLOGY</span>'
        '<span class="stage-arrow">──▸</span>'
        '<span class="stage-pill p3">03 :: INPUT &amp; SOLVE</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    # --- STEP 1: Select Sudoku Type ---
    st.markdown(
        '<div class="step-heading"><span class="stage-tag">STEP 1 —</span>'
        "Select Sudoku Type</div>",
        unsafe_allow_html=True,
    )
    type_help = {
        "Numerical": "Standard digits 1–N (e.g., 1–4, 1–9, 1–16, 1–25).",
        "Alphabetical": "First N uppercase letters (A–D, A–I, A–P, A–Y).",
        "Alphanumerical": "Standard Hexadoku mapping (0–9 + A–F for 16×16, 0–9 + A–O for 25×25) or custom symbols.",
    }
    manual_type = st.radio(
        "Choose symbol type",
        options=SUDOKU_TYPES,
        index=SUDOKU_TYPES.index(st.session_state.manual_type),
        horizontal=True,
        format_func=lambda t: f"{t}",
        help=" ".join(f"{k}: {v}" for k, v in type_help.items()),
        key="manual_type_radio",
        label_visibility="collapsed",
    )
    st.caption(type_help[manual_type])
    st.session_state.manual_type = manual_type

    # --- STEP 2: Select Grid Size (with Subgrid Box Dimensions) ---
    st.markdown(
        '<div class="step-heading"><span class="stage-tag">STEP 2 —</span>'
        "Select Grid Size (with Subgrid Box Dimensions)</div>",
        unsafe_allow_html=True,
    )
    sz_col, to_col = st.columns([2.2, 1.0])
    with sz_col:
        manual_size = st.selectbox(
            "Grid Size",
            options=ORDERED_GRID_SIZES,
            index=ORDERED_GRID_SIZES.index(st.session_state.manual_size),
            format_func=format_size_label,
            key="manual_size_select",
        )
    st.session_state.manual_size = manual_size
    manual_box_r, manual_box_c = get_box_dims(manual_size)

    with to_col:
        manual_timeout = st.number_input(
            "Solver Timeout (seconds)",
            min_value=1.0,
            max_value=60.0,
            value=10.0 if manual_size >= 16 else 5.0,
            step=1.0,
            key="manual_timeout_input",
        )

    manual_custom_raw = ""
    if manual_type == "Alphanumerical":
        manual_custom_raw = st.text_input(
            "Custom Symbol Mapping (optional — leave blank for standard 0–9 + A–Z)",
            value=st.session_state.manual_custom_syms,
            placeholder=f"e.g. {' '.join(get_symbol_set('Alphanumerical', manual_size)[0])}",
            key="manual_custom_syms_input",
        )
        st.session_state.manual_custom_syms = manual_custom_raw

    manual_symbols, manual_sym_err = get_symbol_set(manual_type, manual_size, manual_custom_raw)
    if manual_sym_err:
        st.warning(f"Custom symbol error: {manual_sym_err} Falling back to default symbols.")

    _render_symbol_chips(manual_symbols, manual_type, manual_size)

    # Reset manual grid cleanly if type / size / custom symbol set changed
    current_sig = (manual_type, manual_size, tuple(manual_symbols))
    if st.session_state.manual_last_sig != current_sig:
        st.session_state.manual_grid = empty_symbol_grid(manual_size)
        st.session_state.manual_version += 1
        st.session_state.manual_result = None
        st.session_state.manual_invalid = []
        st.session_state.manual_clue_mask = None
        st.session_state.manual_last_sig = current_sig

    # Live CS/Math Spec HUD for the active topology
    _render_spec_hud(
        size=manual_size,
        box_r=manual_box_r,
        box_c=manual_box_c,
        clue_count=_count_clues(st.session_state.manual_grid),
    )

    # --- STEP 3: Dynamic Grid Entry & Controls ---
    st.markdown(
        '<div class="step-heading"><span class="stage-tag">STEP 3 —</span>'
        "Dynamic Grid Entry &amp; Controls</div>",
        unsafe_allow_html=True,
    )

    act_solve, act_sample, act_clear, act_spacer = st.columns([1.45, 1.5, 1.15, 2.0])
    solve_clicked = act_solve.button(
        "⚡ Apply & Solve",
        type="primary",
        use_container_width=True,
        key="manual_solve_btn",
    )
    sample_clicked = act_sample.button(
        "🎲 Load Sample Puzzle",
        use_container_width=True,
        key="manual_sample_btn",
    )
    clear_clicked = act_clear.button(
        "🧹 Clear Grid",
        use_container_width=True,
        key="manual_clear_btn",
    )

    if sample_clicked:
        st.session_state.manual_grid = get_sample_puzzle(manual_size, manual_symbols)
        st.session_state.manual_version += 1
        st.session_state.manual_result = None
        st.session_state.manual_invalid = []
        st.session_state.manual_clue_mask = None
        st.rerun()

    if clear_clicked:
        st.session_state.manual_grid = empty_symbol_grid(manual_size)
        st.session_state.manual_version += 1
        st.session_state.manual_result = None
        st.session_state.manual_invalid = []
        st.session_state.manual_clue_mask = None
        st.rerun()

    # Optional quick bulk import expander (especially handy for 16×16 / 25×25)
    with st.expander("📋 Bulk Paste Puzzle (stdin import)", expanded=False):
        st.caption(
            "Paste a puzzle with `.` or `-` (or `0` if not in symbol set) for blanks. "
            "Use spaces/commas between cells for multi-digit symbols like `10`–`25`."
        )
        bulk_text = st.text_area(
            "Puzzle text",
            height=110,
            key="manual_bulk_text",
            label_visibility="collapsed",
        )
        if st.button("Import into Grid", key="manual_bulk_import_btn"):
            parsed_grid, bulk_err = parse_bulk_text(bulk_text, manual_size, manual_symbols)
            if bulk_err:
                st.error(bulk_err)
            elif parsed_grid is not None:
                st.session_state.manual_grid = parsed_grid
                st.session_state.manual_version += 1
                st.session_state.manual_result = None
                st.session_state.manual_invalid = []
                st.session_state.manual_clue_mask = None
                st.rerun()

    # Live issue detection for visual feedback on invalid symbols and conflicts
    manual_grid_state = st.session_state.manual_grid
    live_invalid_cells = _find_live_cell_issues(manual_grid_state, manual_symbols)
    live_conflict_cells = (
        st.session_state.manual_result.conflict_cells
        if st.session_state.manual_result is not None
        and st.session_state.manual_result.status == "invalid_input"
        else set()
    )

    if manual_size >= 16:
        with act_spacer:
            manual_editor_mode = st.radio(
                "Editor View",
                options=["Bold-Border Cell Grid", "Fast Table Editor"],
                horizontal=True,
                key="manual_editor_style",
                label_visibility="collapsed",
            )
    else:
        manual_editor_mode = "Bold-Border Cell Grid"

    if manual_editor_mode == "Fast Table Editor":
        current_manual_grid = _render_data_editor_matrix(
            prefix="man",
            version=st.session_state.manual_version,
            grid_data=manual_grid_state,
            size=manual_size,
            box_r=manual_box_r,
            box_c=manual_box_c,
            symbols=manual_symbols,
            invalid_cells=live_invalid_cells,
            conflict_cells=live_conflict_cells,
        )
    else:
        current_manual_grid = _render_editable_matrix(
            prefix="man",
            version=st.session_state.manual_version,
            grid_data=manual_grid_state,
            size=manual_size,
            box_r=manual_box_r,
            box_c=manual_box_c,
            symbols=manual_symbols,
            invalid_cells=live_invalid_cells,
            conflict_cells=live_conflict_cells,
            compact=False,
        )

    st.session_state.manual_grid = current_manual_grid

    # Immediate per-entry validation feedback
    current_bad_cells = _find_live_cell_issues(current_manual_grid, manual_symbols)
    if current_bad_cells:
        sample_bad = ", ".join(
            f"R{r+1}C{c+1} ('{current_manual_grid[r][c]}')"
            for r, c in sorted(current_bad_cells)[:10]
        )
        st.error(
            f"Invalid input detected at {sample_bad}. "
            f"Allowed symbols for {manual_type} {manual_size}×{manual_size}: `{' '.join(manual_symbols)}`."
        )

    if solve_clicked:
        res, inv, cmask = _validate_and_solve(
            symbol_grid=current_manual_grid,
            size=manual_size,
            box_r=manual_box_r,
            box_c=manual_box_c,
            symbols=manual_symbols,
            timeout_seconds=manual_timeout,
        )
        st.session_state.manual_result = res
        st.session_state.manual_invalid = inv
        st.session_state.manual_clue_mask = cmask
        st.rerun()

    if st.session_state.manual_result is not None or st.session_state.manual_invalid:
        st.divider()
        _render_solve_output(
            result=st.session_state.manual_result,
            invalid_entries=st.session_state.manual_invalid,
            input_grid=st.session_state.manual_grid,
            clue_mask=st.session_state.manual_clue_mask,
            size=manual_size,
            box_r=manual_box_r,
            box_c=manual_box_c,
            symbols=manual_symbols,
            mode_tag="manual",
        )

# Footer
st.markdown(
    '<div class="nerd-footer">'
    '<span>SUDOKU // CSP ENGINE</span> · '
    'Bitmask Exact-Constraint Solver · Naked &amp; Hidden Singles + MRV Backtracking · '
    'OpenCV + Tesseract / EasyOCR Vision Pipeline'
    '</div>',
    unsafe_allow_html=True,
)
