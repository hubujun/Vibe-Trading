import json
from pathlib import Path

base = Path("/Users/laohu/Vibe-Trading/frontend/src/i18n/locales")


def paths(obj, prefix=""):
    out = []
    for k, v in obj.items():
        p = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.extend(paths(v, p))
        else:
            out.append(p)
    return out


en = json.loads((base / "en.json").read_text(encoding="utf-8"))
en_keys = set(paths(en))
for f in sorted(base.glob("*.json")):
    if f.name == "en.json":
        continue
    keys = set(paths(json.loads(f.read_text(encoding="utf-8"))))
    missing = sorted(en_keys - keys)
    if missing:
        print(f"{f.name}: {len(missing)} missing")
        for m in missing:
            print("   ", m)
