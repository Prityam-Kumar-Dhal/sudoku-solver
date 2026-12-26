# SUDOKU // CSP Engine

> **Live Demo:** [https://your-app.streamlit.app](https://your-app.streamlit.app) *(replace with your deployed Streamlit Community Cloud URL)*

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
- `packages.txt` — System dependency (`tesseract-ocr`) installed automatically by Streamlit Community Cloud.
- `.gitignore` — Excludes virtual environments, bytecode, secrets, and temporary/debug images.

## Local Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed in your terminal (typically `http://localhost:8501`).

### Local OCR Setup (Mode A)
- **Linux:** `sudo apt-get install tesseract-ocr`
- **macOS:** `brew install tesseract`
- **Windows:** Install Tesseract from the [UB-Mannheim wiki](https://github.com/UB-Mannheim/tesseract/wiki) and add it to `PATH` (or paste its path inside **Vision Kernel & OCR Engine Settings**).
- **Optional EasyOCR Fallback (no binary needed):** Uncomment `easyocr>=1.7.1` in `requirements.txt` for local use. *(Kept optional by default because PyTorch can exceed Streamlit Community Cloud's free ~1 GB RAM limit.)*

## Deploying on Streamlit Community Cloud (Free)

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, pick your repository/branch, set **Main file path** to `app.py`, and click **Deploy**.
4. Streamlit Community Cloud automatically installs `packages.txt` (`tesseract-ocr`) and `requirements.txt` (`opencv-python-headless`, `pytesseract`, etc.).
5. Copy your live `https://<your-app>.streamlit.app` URL into the **Live Demo** link at the top of this README.
