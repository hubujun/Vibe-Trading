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


def exists(obj, path):
    cur = obj
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return False
        cur = cur[p]
    return True


def get(obj, path):
    cur = obj
    for p in path.split("."):
        cur = cur[p]
    return cur


en = json.loads((base / "en.json").read_text(encoding="utf-8"))
tr = json.loads((base / "tr.json").read_text(encoding="utf-8"))
missing = [k for k in paths(en) if not exists(tr, k)]
out = {k: get(en, k) for k in missing}
Path("/Users/laohu/Vibe-Trading/.scratch/tr_missing.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
)
print("count:", len(out))
for k, v in list(out.items())[:30]:
    print(f"{k} = {v!r}")
