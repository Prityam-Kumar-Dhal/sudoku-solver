# SUDOKU // CSP Engine

> **Open App:** [Launch the Sudoku Solver](https://sudoku-solver-ecncrptocss74cu8rawhpb.streamlit.app/)

A colorful, interactive multi-size Sudoku Solver built with **Python + Streamlit**. Supports **Numerical**, **Alphabetical**, and **Alphanumerical** (including custom symbol sets) Sudoku puzzles from **4×4 up to 25×25** (plus rectangular-box sizes `6×6`, `8×8`, `10×10`, `12×12`, `15×15`, `18×18`, `20×20`, `24×24`), with both **Manual Grid Building** and **Image Upload OCR Auto-Fill**.

## Highlights

- **High-Performance Solver (`solver.py`):** Arbitrary-precision integer bitmasks with Naked & Hidden Singles constraint propagation, Minimum Remaining Values (MRV) + degree-heuristic backtracking, and a configurable timeout.
- **Robust Diagnostics:** Pre-checks every row, column, and subgrid box for duplicates (highlighting exact conflicting cells in red), detects unsolvable configurations cleanly, and displays live solve telemetry (`Time Taken`, `Backtracks`, `Propagated`, `Solve Rate`, `Solver Method`).
- **Dual Input Modes (`app.py`):**
  - **Mode A — Image Upload (OCR Auto-Fill):** OpenCV perspective warp, `N×N` grid slicing, ink-density & contour-area blank filtering, cross-platform **Tesseract OCR** (`pytesseract`) with optional **EasyOCR** fallback, and a side-by-side **Editable Verification Step**.
  - **Mode B — Manual Grid Builder:** Guided 3-step setup (`Type → Size → Grid & Solve`), live bitmask/search-space spec HUD, crisp bold-bordered grids, bulk text paste, sample puzzles, and `.TXT` / `.CSV` exports.

## Project Structure

- `app.py` — Streamlit web application & aurora math-lab UI.
- `solver.py` — Bitmask constraint propagation + MRV backtracking engine.
- `ocr_engine.py` — Cross-platform OpenCV + Tesseract/EasyOCR detection pipeline.
- `utils.py` — Grid topologies, symbol sets, sample puzzle generator, bulk parser, and HTML renderer.
- `requirements.txt` — Cloud-safe Python dependencies (`opencv-python-headless`, `pytesseract`, etc.).
- `packages.txt` — System dependency (`tesseract-ocr`) for OCR support on Linux/cloud.

## Local Setup

```bash
pip install -r requirements.txt
streamlit run app.py
