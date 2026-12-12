"""Re-add locale leaf keys that existed before the sync but are absent now.

Usage: python3 scripts/_tmp_restore_locale_keys.py <backup-ref>
Only string leaves are restored; existing values are never overwritten.
"""
import json
import subprocess
import sys

ref = sys.argv[1]
files = [ln.strip() for ln in subprocess.run(
    ["git", "ls-tree", "-r", "--name-only", ref, "frontend/src/i18n/locales/"],
    capture_output=True, text=True).stdout.splitlines() if ln.strip().endswith(".json")]


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        kk = f"{p}.{k}" if p else k
        if isinstance(v, dict):
            out.update(flat(v, kk))
        else:
            out[kk] = v
    return out


def set_path(d, dotted, value):
    parts = dotted.split(".")
    cur = d
    for k in parts[:-1]:
        nxt = cur.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[k] = nxt
        cur = nxt
    cur.setdefault(parts[-1], value)


for path in files:
    r = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, text=True)
    if r.returncode != 0:
        continue
    try:
        old = json.loads(r.stdout)
    except Exception:
        continue
    cur = json.load(open(path, encoding="utf-8"))
    fo, fn = flat(old), flat(cur)
    missing = {k: v for k, v in fo.items() if k not in fn}
    if not missing:
        print(f"{path.split('/')[-1]}: nothing missing")
        continue
    for k, v in missing.items():
        set_path(cur, k, v)
    open(path, "w", encoding="utf-8").write(json.dumps(cur, ensure_ascii=False, indent=2) + "\n")
    print(f"{path.split('/')[-1]}: restored {len(missing)} keys")
