from __future__ import annotations

import re
import sys
from pathlib import Path

SINGLE_LINE_SPLIT = r"""    function splitAdjoiningLabelLines(label) {
      const text = String(label || "").replace(/\s+/g, " ").trim();
      return [text];
    }"""


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    index_html = root / "index.html"
    if not index_html.is_file():
        print(f"[ERROR] Could not find {index_html.resolve()}")
        return 1

    raw = index_html.read_text(encoding="utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")

    # 1. Force all adjoining labels to stay on a single line
    split_re = re.compile(
        r"^[ \t]*function splitAdjoiningLabelLines\([^)]*\) \{[\s\S]*?(?=\n\n[ \t]*function buildScrAndPreview\()",
        re.MULTILINE,
    )
    text, count = split_re.subn(lambda _: SINGLE_LINE_SPLIT, text, count=1)
    if count != 1:
        print("[ERROR] Could not locate splitAdjoiningLabelLines in index.html.")
        return 1

    # 2. Allow single-line labels to shrink smoothly on short edges / 1:100 scale
    text = text.replace(
        "const tryHeight = Math.max(0.35, baseFittedHeight * hScale);",
        "const tryHeight = Math.max(Math.min(0.25, 0.55 * geScale), baseFittedHeight * hScale);",
    )

    index_html.write_text(text.replace("\n", nl), encoding="utf-8")
    print("[OK] Patched index.html — all adjoining labels now stay on one line.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())