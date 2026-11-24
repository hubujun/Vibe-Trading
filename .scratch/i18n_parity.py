import json
import subprocess


def show(ref: str, path: str):
    return json.loads(subprocess.check_output(["git", "show", f"{ref}:{path}"]))


def paths(obj, prefix=""):
    out = []
    for k, v in obj.items():
        p = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.extend(paths(v, p))
        else:
            out.append(p)
    return out


for ref in ("main", "HEAD"):
    en = set(paths(show(ref, "frontend/src/i18n/locales/en.json")))
    tr = set(paths(show(ref, "frontend/src/i18n/locales/tr.json")))
    print(f"{ref}: en={len(en)} tr={len(tr)} tr_missing={len(en - tr)} tr_extra={len(tr - en)}")
    for lang in ("zh-CN", "ja", "de"):
        loc = set(paths(show(ref, f"frontend/src/i18n/locales/{lang}.json")))
        print(f"   {lang}: missing={len(en - loc)}")
