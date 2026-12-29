#!/usr/bin/env python3
"""Build _site/: the root app + one website per zip in zips/.
- Zips sharing a base name (fly-v1.zip, fly-v2.zip, fly-2026-12-29.zip) are one site;
  the newest (git commit time, then version number) wins and older zips are deleted.
- Each kept zip is unzipped to _site/sites/<name>/ (a single top-level folder is flattened)."""
import html, re, shutil, subprocess, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIPS, OUT = ROOT / "zips", ROOT / "_site"
VER = re.compile(r"[-_ ](\d{4}-\d{2}-\d{2}|\d{8}|v?\d+(?:\.\d+)*)$", re.I)

COPY = re.compile(r"(\s*\(\d+\)|[-_ ]copy)$", re.I)  # "site (1)", "site(2)", "site copy"
def base(stem):
    while True:  # strip stacked suffixes, e.g. "site-v2 (1)"
        new = VER.sub("", COPY.sub("", stem).strip())
        if not new or new == stem: return stem
        stem = new
def slug(s): return re.sub(r"[^a-z0-9._-]+", "-", s.lower()).strip("-") or "site"
def natkey(s): return [int(x) for x in re.findall(r"\d+", s)]

def commit_time(p):
    r = subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(p)], cwd=ROOT, capture_output=True, text=True)
    return int(r.stdout.strip()) if r.stdout.strip() else int(p.stat().st_mtime)

def extract(z, dest):
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():  # block zip-slip
            if not (tmp / m.filename).resolve().is_relative_to(tmp.resolve()):
                raise SystemExit(f"unsafe path in {z.name}: {m.filename}")
        zf.extractall(tmp)
    shutil.rmtree(tmp / "__MACOSX", ignore_errors=True)
    items = [e for e in tmp.iterdir() if e.name != ".DS_Store"]
    src = items[0] if len(items) == 1 and items[0].is_dir() else tmp
    shutil.rmtree(dest, ignore_errors=True)
    shutil.move(str(src), str(dest)); shutil.rmtree(tmp, ignore_errors=True)
    if not (dest / "index.html").exists(): print(f"WARNING: {z.name} has no index.html at its root")

def main():
    ZIPS.mkdir(exist_ok=True)
    groups = {}
    for z in (p for p in ZIPS.iterdir() if p.suffix.lower() == ".zip"): groups.setdefault(base(z.stem).lower(), []).append(z)
    shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir()
    shutil.copy(ROOT / "index.html", OUT / "index.html"); (OUT / ".nojekyll").touch()
    if (ROOT / "engine").is_dir(): shutil.copytree(ROOT / "engine", OUT / "engine")
    sites = []
    for name, items in sorted(groups.items()):
        items.sort(key=lambda p: (commit_time(p), natkey(p.stem)))
        newest = items[-1]
        for old in items[:-1]:
            print(f"replacing {old.name} with {newest.name}"); old.unlink()
        s = slug(name); extract(newest, OUT / "sites" / s); sites.append((s, newest.name))
        print(f"built sites/{s}/ from {newest.name}")
    rows = "".join(f'<li><a href="{html.escape(s)}/">{html.escape(s)}</a> <small>({html.escape(z)})</small></li>' for s, z in sites)
    (OUT / "sites").mkdir(exist_ok=True)
    (OUT / "sites" / "index.html").write_text(f'<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sites</title><body style="font-family:system-ui;padding:16px"><h1>Sites</h1><ul>{rows or "<li>No zips yet</li>"}</ul><a href="../">Back</a>')

main()
