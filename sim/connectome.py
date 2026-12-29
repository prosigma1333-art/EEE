"""Download the FlyWire v783 connectome ONCE (server side) and boil it down to a small cached file.
Raw download is ~853 MB; the processed cache is far smaller and is what gets saved between runs."""
import hashlib, shutil, sys, urllib.request
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.compute as pc, pyarrow.feather as feather, scipy.sparse as sp

BASE = "https://zenodo.org/records/10676866/files/"
FILES = {"proofread_connections_783.feather": "f48f972d262323a102aed49af1396b8a",
         "proofread_root_ids_783.npy": "e0e6c19732fd8c7a4e39a2d170105421"}
NT = {"ach_avg": 1.0, "gaba_avg": -1.0, "glut_avg": -1.0, "oct_avg": .3, "ser_avg": .3, "da_avg": .3}

def download(name, dest):
    out = dest / name
    for attempt in range(5):
        have = out.stat().st_size if out.exists() else 0
        req = urllib.request.Request(f"{BASE}{name}?download=1", headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(out, "ab" if have and r.status == 206 else "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        except Exception as e:
            print(f"download retry {attempt}: {e}"); continue
        h = hashlib.md5()
        with open(out, "rb") as f:
            for blk in iter(lambda: f.read(1 << 22), b""): h.update(blk)
        if h.hexdigest() == FILES[name]: return out
        print("checksum mismatch, restarting"); out.unlink()
    sys.exit(f"could not download {name}")

def process(raw_feather, raw_ids, out, chunk=2_000_000):
    ids = np.sort(np.load(raw_ids)); n = len(ids)
    tbl = feather.read_table(raw_feather, memory_map=True)
    names = pc.unique(tbl["neuropil"]).cast(pa.string()); R = len(names)
    rows, cols, vals = [], [], []
    reg = np.zeros(n * R, np.float32); indeg = np.zeros(n, np.float32); outdeg = np.zeros(n, np.float32)
    for i in range(0, tbl.num_rows, chunk):
        t = tbl.slice(i, chunk)
        pre = t["pre_pt_root_id"].to_numpy(); post = t["post_pt_root_id"].to_numpy()
        pi = np.searchsorted(ids, pre).clip(max=n - 1); qi = np.searchsorted(ids, post).clip(max=n - 1)
        ok = (ids[pi] == pre) & (ids[qi] == post)
        cnt = t["syn_count"].to_numpy().astype(np.float32)
        w = cnt * sum(s * t[c].to_numpy().astype(np.float32) for c, s in NT.items())
        code = pc.index_in(t["neuropil"].cast(pa.string()), value_set=names).to_numpy(zero_copy_only=False).astype(np.int64)
        pi, qi, w, cnt, code = pi[ok], qi[ok], w[ok], cnt[ok], code[ok]
        rows.append(qi.astype(np.int32)); cols.append(pi.astype(np.int32)); vals.append(w)
        reg += np.bincount(qi * R + code, weights=cnt, minlength=n * R).astype(np.float32)
        indeg += np.bincount(qi, weights=cnt, minlength=n); outdeg += np.bincount(pi, weights=cnt, minlength=n)
        print(f"processed {min(i + chunk, tbl.num_rows):,}/{tbl.num_rows:,} rows", flush=True)
    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    A.sum_duplicates()
    np.savez_compressed(out, data=A.data.astype(np.float32), indices=A.indices, indptr=A.indptr, shape=np.array(A.shape),
                        ids=ids, region_of=reg.reshape(n, R).argmax(1).astype(np.int16), region_names=np.array(names.to_pylist()),
                        indeg=indeg, outdeg=outdeg)

def ensure(data_dir, raw_dir="raw"):
    data_dir, raw_dir = Path(data_dir), Path(raw_dir); data_dir.mkdir(exist_ok=True, parents=True)
    out = data_dir / "connectome_783.npz"
    if out.exists(): print("connectome cache hit, nothing to download"); return out
    raw_dir.mkdir(exist_ok=True, parents=True)
    paths = {k: download(k, raw_dir) for k in FILES}
    process(paths["proofread_connections_783.feather"], paths["proofread_root_ids_783.npy"], out)
    shutil.rmtree(raw_dir, ignore_errors=True)
    return out

if __name__ == "__main__": ensure(sys.argv[1] if len(sys.argv) > 1 else "data")
