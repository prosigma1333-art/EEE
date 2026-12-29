"""Run the whole-brain FlyWire connectome (leaky integrate-and-fire) as a reservoir that plays chess vs Stockfish.
Board -> stimulates input neurons -> real wiring computes -> sampled neuron activity -> dopamine-gated readout picks the move.
Writes a replay zip (static viewer + frames) that your deploy workflow publishes."""
import argparse, collections, json, shutil, time, zipfile
from pathlib import Path
import numpy as np, scipy.sparse as sp, chess, chess.engine
from connectome import ensure

STEPS, DECAY, AMP, EPS, T, LR = 30, .8, .6, .08, .5, .4
HERE = Path(__file__).parent

class Brain:
    def __init__(s, npz, R=2048, seed=0):
        d = np.load(npz); rng = np.random.default_rng(seed)
        s.A = sp.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"])); s.n = s.A.shape[0]
        s.region_of = d["region_of"].astype(np.int64); s.regions = [str(x) for x in d["region_names"]]; s.nreg = len(s.regions)
        indeg, outdeg = d["indeg"], d["outdeg"]
        cand = np.where(outdeg > 0)[0]; s.inp = cand[np.argsort(indeg[cand], kind="stable")[:3000]]   # few inputs = sensory-like
        s.feat = rng.choice(s.inp, (768, 12))
        pool = np.setdiff1d(np.where(indeg > 0)[0], s.inp); s.read = rng.choice(pool, min(R, len(pool)), replace=False)
        s.viz = rng.choice(s.n, 300, replace=False); s.rcount = np.maximum(1, np.bincount(s.region_of, minlength=s.nreg))
        s.W = np.zeros((4096, len(s.read)), np.float32); s.pain = {}; s.gain = None

    def run(s, board):
        I = np.zeros(s.n, np.float32)
        for sq, p in board.piece_map().items(): I[s.feat[(p.piece_type - 1 + 6 * (p.color == chess.BLACK)) * 64 + sq]] = AMP
        g = s.gain if s.gain else 1.0
        v = np.zeros(s.n, np.float32); spk = v.copy(); cnt = v.copy()
        for _ in range(STEPS):
            v = v * DECAY + g * (s.A @ spk) + I; spk = (v >= 1).astype(np.float32); v[spk > 0] = 0; cnt += spk
        return cnt

    def calibrate(s, board):
        best = None
        for g in [.01, .02, .05, .1, .2, .4, .8, 1.6]:
            s.gain = g; frac = s.run(board).sum() / (s.n * STEPS); print(f"gain {g}: {frac:.4f} spikes/neuron/step", flush=True)
            if frac >= .01 and best is None: best = g
            if frac > .25: break
        s.gain = best or g; print("using gain", s.gain)

    def state(s, cnt):
        x = np.log1p(cnt[s.read]); x -= x.mean(); return x / (np.linalg.norm(x) + 1e-6)

    def pick(s, board, x):
        key = " ".join(board.fen().split()[:4]); ms = list(board.legal_moves)
        idx = np.array([m.from_square * 64 + m.to_square for m in ms])
        v = s.W[idx] @ x - 3 * np.array([s.pain.get(key + m.uci(), 0) for m in ms])
        if np.random.random() < EPS: i = np.random.randint(len(ms))
        else: p = np.exp((v - v.max()) / T); i = np.random.choice(len(ms), p=p / p.sum())
        return ms[i], idx[i], key

def play(brain, eng, depth, st, frames, rec):
    board = chess.Board()
    for _ in range(2): board.push(np.random.choice(list(board.legal_moves)))
    lim = chess.engine.Limit(depth=depth)
    while not board.is_game_over() and board.ply() < 80:
        before = eng.analyse(board, lim)["score"].white().score(mate_score=10000)
        cnt = brain.run(board); x = brain.state(cnt); m, idx, key = brain.pick(board, x); san = board.san(m)
        board.push(m); reply = None; f1 = board.fen()
        if board.is_checkmate(): loss = 0
        elif board.is_game_over(): loss = max(0, before)
        else:
            info = eng.analyse(board, lim); loss = max(0, before - info["score"].white().score(mate_score=10000)); reply = info["pv"][0]
        r = 1 if loss <= 30 else -min(2, loss / 150) if loss >= 150 else 0
        brain.W[idx] = np.clip(brain.W[idx] + LR * r * x, -6, 6)
        if r < 0: brain.pain[key + m.uci()] = brain.pain.get(key + m.uci(), 0) + 1
        st["moves"] += 1; rec.append(1 if loss >= 150 else 0)
        if reply: board.push(reply)
        rc = np.bincount(brain.region_of, weights=cnt, minlength=brain.nreg) / brain.rcount
        frames.append({"g": st["games"], "p": board.ply(), "f": f1, "f2": board.fen() if reply else f1, "m": m.uci(), "s": san, "l": int(loss),
                       "r": round(r, 2), "reg": [int(v) for v in 255 * rc / (rc.max() + 1e-9)], "n": "".join(str(min(9, int(c))) for c in cnt[brain.viz])})
    if board.is_checkmate(): st["w" if board.turn == chess.BLACK else "l"] += 1
    else: st["d"] += 1
    st["games"] += 1; st["hist"].append(round(100 * sum(rec) / max(1, len(rec)))); st["hist"] = st["hist"][-400:]

def write_replay(brain, frames, st, out, keep=3000):
    tmp = Path("replay_tmp"); shutil.rmtree(tmp, ignore_errors=True); (tmp / "c").mkdir(parents=True)
    frames = frames[-keep:]; chunks = []
    for i in range(0, len(frames), 200):
        name = f"c/{i // 200:03d}.json"; (tmp / name).write_text(json.dumps(frames[i:i + 200], separators=(",", ":"))); chunks.append(name)
    (tmp / "manifest.json").write_text(json.dumps({"regions": brain.regions, "viz": brain.region_of[brain.viz].tolist(), "chunks": chunks, "neurons": brain.n,
        "synapses_nnz": int(brain.A.nnz), "stats": st, "updated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}, separators=(",", ":")))
    shutil.copy(HERE / "viewer.html", tmp / "index.html")
    out = Path(out); out.parent.mkdir(exist_ok=True, parents=True); out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in tmp.rglob("*"):
            if p.is_file(): z.write(p, p.relative_to(tmp))
    shutil.rmtree(tmp); print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")

def main():
    a = argparse.ArgumentParser(); a.add_argument("--minutes", type=float, default=30); a.add_argument("--games", type=int, default=10**9)
    a.add_argument("--depth", type=int, default=6); a.add_argument("--data", default="data"); a.add_argument("--state", default="state")
    a.add_argument("--out", default="zips/fly-replay.zip"); a.add_argument("--engine", default=shutil.which("stockfish") or "/usr/games/stockfish")
    a = a.parse_args(); np.random.seed(int(time.time()) % 2**31)
    brain = Brain(ensure(a.data)); sd = Path(a.state); sd.mkdir(exist_ok=True)
    st = {"games": 0, "moves": 0, "w": 0, "l": 0, "d": 0, "hist": []}; sf = sd / "brain.npz"
    if sf.exists():
        d = np.load(sf, allow_pickle=False)
        if d["W"].shape == brain.W.shape:
            brain.W = d["W"].astype(np.float32); brain.pain = json.loads(str(d["pain"])); st = json.loads(str(d["st"])); brain.gain = float(d["gain"]); print("resumed saved brain:", st["games"], "games")
    if not brain.gain: brain.calibrate(chess.Board())
    rec = collections.deque(maxlen=300); frames = []; end = time.time() + a.minutes * 60; g0 = st["games"]
    with chess.engine.SimpleEngine.popen_uci(a.engine) as eng:
        while time.time() < end and st["games"] - g0 < a.games:
            play(brain, eng, a.depth, st, frames, rec)
            print(f"game {st['games']} W{st['w']} L{st['l']} D{st['d']} bad%={st['hist'][-1]} pain={len(brain.pain)}", flush=True)
            if st["games"] % 5 == 0: np.savez_compressed(sf, W=brain.W.astype(np.float16), pain=json.dumps(brain.pain), st=json.dumps(st), gain=brain.gain)
    np.savez_compressed(sf, W=brain.W.astype(np.float16), pain=json.dumps(brain.pain), st=json.dumps(st), gain=brain.gain)
    write_replay(brain, frames, st, a.out)

if __name__ == "__main__": main()
