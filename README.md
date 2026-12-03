# Title to AutoCAD

Local-first tool for reading Philippine land-title pages with Ollama Vision,
reviewing parcel traverses, and exporting AutoCAD `.SCR` and `.DXF` drawings.

## Project layout

```text
index.html
scan_title.py
template_lmb.dxf
test_scan_title.py
requirements.txt
```

## Prerequisites

- Python 3.11 or newer
- Ollama installed locally, with the vision model:

  ```bash
  ollama pull qwen2.5vl:3b
  ```

- Install Python dependencies:

  ```bash
  pip install -r requirements.txt
  ```

## Run

Start the local service:

```bash
py -3.11 scan_title.py --serve
```

It listens at <http://127.0.0.1:8765> and provides `/deep-read`, `/scan`,
`/correct`, `/ollama/models`, `/export-ge-dxf`, and `/health`. Open `index.html`
in a browser to use the app. The GE / LMB Form C-1A DXF export clones
`template_lmb.dxf`; keep that file beside `scan_title.py`.

The drawing workspace defaults to the GE / LMB C-1A preset. Use the header
controls to refresh the local Ollama model list and save or load project JSON.
The preview toolbar switches between Lot View and the full C-1A sheet layout.

## Test

```bash
python -m unittest test_scan_title.py
```
