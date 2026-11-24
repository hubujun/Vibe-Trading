"""Insert the fork-only Turkish strings into frontend/src/i18n/locales/tr.json.

Keys are inserted in en.json order so the file reads like its siblings, then the
result is written back with the same 2-space formatting the locale files use.
"""

import json
from pathlib import Path

LOCALES = Path("/Users/laohu/Vibe-Trading/frontend/src/i18n/locales")
new = json.loads(Path("/Users/laohu/Vibe-Trading/.scratch/tr_new.json").read_text(encoding="utf-8"))
en = json.loads((LOCALES / "en.json").read_text(encoding="utf-8"))
tr = json.loads((LOCALES / "tr.json").read_text(encoding="utf-8"))


def merge(dst, src, prefix=""):
    """Copy src into dst, keeping dst's key order and appending src-only keys."""
    out = {}
    for k, v in src.items():
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out[k] = merge(dst.get(k, {}), v, full)
        else:
            if k in dst:
                out[k] = dst[k]
            elif full in new:
                out[k] = new[full]
            else:
                raise KeyError(f"no translation for {full}")
    for k, v in dst.items():  # keep fork-only extras (should be none)
        if k not in out:
            out[k] = v
    return out


merged = merge(tr, en)
(LOCALES / "tr.json").write_text(
    json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print("tr.json keys written:", len(new))
