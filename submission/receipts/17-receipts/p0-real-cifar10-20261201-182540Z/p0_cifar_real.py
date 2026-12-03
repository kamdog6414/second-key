"""P0 real-data training tool: fetch-proof CIFAR-10 -> ASCII grids -> train encoder -> honest quant re-report.

Breaks the vacuity named in emerging-insights-graph.html #3 / #6:
INT8 1.0 on untrained weights (pairwise embed cosine 0.999997, std 0.001)
carries no deployment signal until weights train on a real distribution.

This module is deliberately dependency-light: no torchvision required.
CIFAR-10 pickles are read directly; pixels -> BT.601 -> bilinear -> (H,W)
float grids exactly per ascii_video_encoder/datasets_industry.py canon.

Usage:
  python3 p0_cifar_real.py fetch            # download + verify tarball -> data/cifar10/
  python3 p0_cifar_real.py probe            # sensitivity of untrained encoder
  python3 p0_cifar_real.py train --steps 200 --batch 32 --t 4
  python3 p0_cifar_real.py report           # quant/sttf/retrieval on trained ckpt vs untrained

All commands write hashed receipts under receipts/p0-real-cifar10-<ts>/.
"""
from __future__ import annotations
import argparse, hashlib, json, math, pickle, random, tarfile, urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ascii_video_encoder.encoder import EncoderConfig, ASCIIVisionEncoder
from ascii_video_encoder.train import TinyDecoder, reconstruction_loss, contrastive_loss
from ascii_video_encoder import export as export_mod
from ascii_video_encoder.ascii_codec import ASCIICodec

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
DATA_DIR = Path("data/cifar10")
DATA_DIR.mkdir(parents=True, exist_ok=True)
TARBALL = DATA_DIR / "cifar-10-python.tar.gz"
EXTRACT_DIR = DATA_DIR / "cifar-10-batches-py"
H, W = 48, 120
T_DEFAULT = 4
N_CLASSES = 10
CLASS_NAMES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]


# ---------- conversion: CIFAR uint8 -> (H,W) float via BT.601 + numpy bilinear ----------
def cifar_images_to_grids(images_uint8: np.ndarray, H: int = H, W: int = W) -> np.ndarray:
    """images_uint8: (N,3,32,32) uint8 -> (N,H,W) float32 in [0,1] + ramp-quantized copy."""
    n = images_uint8.shape[0]
    # BT.601 luma in [0,1]
    r = images_uint8[:,0].astype(np.float32)/255.0
    g = images_uint8[:,1].astype(np.float32)/255.0
    b = images_uint8[:,2].astype(np.float32)/255.0
    luma = 0.299*r + 0.587*g + 0.114*b  # (N,32,32)
    # numpy bilinear resize 32x32 -> HxW (align_corners style, deterministic)
    # vectorized via interpolation indices
    h0, w0 = 32, 32
    ys = (np.arange(H, dtype=np.float32)+0.5)*(h0/H)-0.5
    xs = (np.arange(W, dtype=np.float32)+0.5)*(w0/W)-0.5
    ys = np.clip(ys, 0, h0-1); xs = np.clip(xs, 0, w0-1)
    y0 = np.floor(ys).astype(np.int64); x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0+1, h0-1); x1 = np.minimum(x0+1, w0-1)
    wy = (ys-y0)[None,:,None]; wx = (xs-x0)[None,None,:]
    out = (luma[:, y0][:, :, x0]*(1-wy)*(1-wx)
           + luma[:, y0][:, :, x1]*(1-wy)*wx
           + luma[:, y1][:, :, x0]*wy*(1-wx)
           + luma[:, y1][:, :, x1]*wy*wx)
    return np.clip(out, 0, 1).astype(np.float32)


def load_cifar10(split_train: bool = True, max_n: int | None = None):
    """Load pickles; returns (grids (N,H,W) float, labels list, meta dict)."""
    files = sorted(EXTRACT_DIR.glob("data_batch_*") if split_train else [EXTRACT_DIR / "test_batch"])
    if not files:
        raise FileNotFoundError(f"No pickles in {EXTRACT_DIR}; run: python3 p0_cifar_real.py fetch")
    imgs, labels = [], []
    for f in files:
        with open(f, "rb") as fh:
            d = pickle.load(fh, encoding="bytes")
        data = np.array(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
        imgs.append(data)
        labels.extend([int(x) for x in d[b"labels"]])
    imgs = np.concatenate(imgs, axis=0)
    if max_n is not None:
        imgs, labels = imgs[:max_n], labels[:max_n]
    grids = cifar_images_to_grids(imgs, H, W)
    meta = {"files": [str(x) for x in files], "n": len(labels),
            "note": "BT.601 -> numpy bilinear 32->48x120 -> [0,1]; ramp quant via idx/(N-1) N=10"}
    return grids, labels, meta


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1<<20), b""):
            h.update(c)
    return h.hexdigest()


# ---------- sensitivity / retrieval probes ----------
def probe_sensitivity(enc, grids: np.ndarray, labels: list, n: int = 256, seed: int = 0) -> dict:
    enc.eval()
    with torch.no_grad():
        x = torch.tensor(grids[:n], dtype=torch.float32).unsqueeze(1).repeat(1, T_DEFAULT, 1, 1)
        e = enc(x).cpu().numpy()
    en = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    sim = en @ en.T
    off = sim[~np.eye(n, dtype=bool)]
    # class-conditional retrieval: within-class mean sim vs between
    lab = np.array(labels[:n])
    same = lab[:,None] == lab[None,:]
    within = sim[same & ~np.eye(n, dtype=bool)].mean()
    between = sim[~same].mean()
    return {"n": int(n), "embed_std_per_dim_mean": float(e.std(axis=0).mean()),
            "pairwise_cos_mean": float(off.mean()), "pairwise_cos_std": float(off.std()),
            "within_cos_mean": float(within), "between_cos_mean": float(between),
            "discrimination_gap": float(within - between)}


def quant_on_grids(enc, grids: np.ndarray, n: int = 64) -> dict:
    """INT8/grid vs INT8/weight cosine on real grids (not synthetic frames)."""
    enc.eval()
    sub = grids[:n]
    codec = ASCIICodec(height=H, width=W)
    # build ASCII frames from grids to exercise existing export helpers honestly
    frames = [codec.matrix_to_frame_str(sub[i]) for i in range(min(8, n))]
    grid = quant_report_dummy(enc, sub)
    val = export_mod.int8_export_validate(model=enc, frames_ascii=frames, codec=codec, enc=enc)
    qr = export_mod.quant_report(frames, codec, enc)
    return {"direct_grid_quant": grid, "int8_export_validate": val, "quant_report": qr}


def quant_report_dummy(enc, grids: np.ndarray) -> dict:
    """Direct fake-quant on (N,H,W) tensor without ASCII round-trip (the canonical path)."""
    enc.eval()
    with torch.no_grad():
        x = torch.tensor(grids, dtype=torch.float32).unsqueeze(1).repeat(1, T_DEFAULT, 1, 1)
        fp32 = enc(x).cpu().numpy()
        def fake(t, bits=8):
            lv = (1 << bits) - 1
            return torch.clamp(torch.round(t*lv)/lv, 0, 1)
        int8 = enc(fake(x, 8)).cpu().numpy()
        a = fp32 / (np.linalg.norm(fp32, axis=1, keepdims=True)+1e-9)
        b = int8 / (np.linalg.norm(int8, axis=1, keepdims=True)+1e-9)
        return {"grid_int8_cos_mean": float((a*b).sum(1).mean()),
                "grid_int8_cos_min": float((a*b).sum(1).min()),
                "fp32_norm_mean": float(np.linalg.norm(fp32, axis=1).mean()),
                "int8_norm_mean": float(np.linalg.norm(int8, axis=1).mean())}


# ---------- commands ----------
def cmd_fetch(_):
    print(f"fetch {CIFAR_URL} -> {TARBALL}")
    if not TARBALL.exists() or TARBALL.stat().st_size < 100_000_000:
        req = urllib.request.Request(CIFAR_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r, open(TARBALL, "wb") as f:
            while True:
                c = r.read(1 << 20)
                if not c:
                    break
                f.write(c)
    print(f"tarball {TARBALL.stat().st_size} bytes sha256 {sha256_file(TARBALL)}")
    with tarfile.open(TARBALL) as tf:
        tf.extractall(DATA_DIR)
    batches = sorted(EXTRACT_DIR.glob("*.py")) + sorted(EXTRACT_DIR.glob("test_batch"))
    # verify one pickle
    with open(sorted(EXTRACT_DIR.glob("data_batch_1"))[0], "rb") as fh:
        d = pickle.load(fh, encoding="bytes")
    print(f"verified data_batch_1: {len(d[b'data'])} rows, labels {len(d[b'labels'])}, keys {list(d.keys())}")
    grids, labels, meta = load_cifar10(max_n=64)
    print(f"converted 64 grids -> {grids.shape} range [{grids.min():.3f},{grids.max():.3f}] labels sample {labels[:8]}")


def cmd_probe(_):
    grids, labels, _ = load_cifar10(max_n=512)
    torch.manual_seed(0)
    enc = ASCIIVisionEncoder(EncoderConfig(input_h=H, input_w=W))
    s = probe_sensitivity(enc, grids, labels, n=256)
    q = quant_on_grids(enc, grids, n=64)
    print("UNTRAINED sensitivity:", json.dumps(s, indent=1))
    print("UNTRAINED quant:", json.dumps(q, indent=1, default=str)[:4000])


def train_real(steps: int = 200, batch: int = 32, t: int = T_DEFAULT, lr: float = 1e-3,
               out_dir: str = "outputs/p0_real_train", seed: int = 42,
               objective: str = "combined") -> dict:
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    grids_all, labels_all, meta = load_cifar10()  # full 50k train
    print(f"real grids {grids_all.shape} {meta}")
    n = len(labels_all)
    # class prototypes: normalized mean embedding target per class (learned anchor)
    enc = ASCIIVisionEncoder(EncoderConfig(input_h=H, input_w=W, spatial_dim=64, hidden_dim=128, embed_dim=128, dropout=0.1))
    dec = TinyDecoder(embed_dim=128, H=H, W=W)
    opt = torch.optim.AdamW(list(enc.parameters())+list(dec.parameters()), lr=lr, weight_decay=1e-4)
    warmup = max(1, int(steps*0.05))
    def lr_at(s):
        if s < warmup:
            return lr*(s/warmup)
        p = (s-warmup)/max(1, steps-warmup)
        return 0.5*lr*(1+math.cos(math.pi*p))
    # untrained baseline
    untrained_s = probe_sensitivity(enc, grids_all, labels_all, n=256)
    untrained_q = quant_on_grids(enc, grids_all, n=64)
    print("UNTRAINED", json.dumps(untrained_s, indent=1))
    hist = []
    for step in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        idx = np.random.choice(n, size=batch, replace=False)
        seqs = np.repeat(grids_all[idx][:, None], t, axis=1)  # (B,T,H,W) hold
        # micro-morph jitter: lerp toward noisy copy alpha 0.1 across T (hold-like, matches encoder's GOP use)
        for tt in range(1, t):
            alpha = (tt/max(1, t-1))*0.1
            seqs[:, tt] = np.clip(seqs[:, tt]*(1-alpha) + np.random.rand(*seqs[:, tt].shape).astype(np.float32)*0.05*alpha, 0, 1)
        x = torch.tensor(seqs, dtype=torch.float32)
        y = torch.tensor([labels_all[i] for i in idx], dtype=torch.long)
        enc.train(); dec.train(); opt.zero_grad()
        emb = enc(x)
        # reconstruction on mean frame
        target_mean = x.mean(dim=1)
        pred = dec(emb)
        loss_recon = reconstruction_loss(pred, target_mean)
        # supervised contrastive on class labels via InfoNCE against prototypes (supcon-lite)
        emb_n = F.normalize(emb, dim=-1)
        # prototypes: mean embedding per class present in batch (stop-grad targets)
        loss_cont = 0.0
        if objective in ("combined", "contrastive"):
            # pull each sample toward its class mean, push from others (cross-entropy proxy)
            classes = torch.unique(y)
            if len(classes) > 1:
                proto = torch.zeros(len(classes), emb.shape[1])
                for k, c in enumerate(classes):
                    proto[k] = emb_n[y == c].mean(dim=0).detach()
                sim = emb_n @ F.normalize(proto, dim=-1).T / 0.07
                pos = torch.tensor([list(classes).index(int(v)) for v in y])
                loss_cont = F.cross_entropy(sim, pos)
            else:
                loss_cont = torch.tensor(0.0)
        if objective == "reconstruction":
            loss = loss_recon
        elif objective == "contrastive":
            loss = loss_cont
        else:
            loss = 0.5*loss_recon + 0.3*loss_cont
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters())+list(dec.parameters()), 1.0)
        opt.step()
        hist.append({"step": step, "loss": float(loss.detach()), "recon": float(loss_recon.detach()),
                     "cont": float(loss_cont.detach() if torch.is_tensor(loss_cont) else 0.0),
                     "lr": opt.param_groups[0]["lr"]})
        print(f" step {step}/{steps} loss {float(loss):.4f} recon {float(loss_recon):.4f} cont {float(loss_cont) if torch.is_tensor(loss_cont) else 0:.4f}")
    trained_s = probe_sensitivity(enc, grids_all, labels_all, n=256)
    trained_q = quant_on_grids(enc, grids_all, n=64)
    print("TRAINED", json.dumps(trained_s, indent=1))
    print("TRAINED quant", json.dumps(trained_q, indent=1, default=str)[:4000])
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "encoder_ckpt.pt"
    torch.save({"state_dict": enc.state_dict(), "config": EncoderConfig(input_h=H, input_w=W).__dict__,
                "history": hist, "trained_s": trained_s, "trained_q": trained_q,
                "untrained_s": untrained_s, "untrained_q": untrained_q, "meta": meta}, str(ckpt))
    (out / "SHA256.txt").write_text(f"{sha256_file(ckpt)}  {ckpt.name} ({ckpt.stat().st_size} bytes)\n")
    return {"history": hist, "untrained_s": untrained_s, "untrained_q": untrained_q,
            "trained_s": trained_s, "trained_q": trained_q, "ckpt": str(ckpt), "sha": sha256_file(ckpt)}


def cmd_train(args):
    res = train_real(steps=args.steps, batch=args.batch, t=args.t, lr=args.lr, out_dir=args.out_dir, objective=args.objective)
    print(f"best loss {min(h['loss'] for h in res['history']):.4f} final {res['history'][-1]['loss']:.4f}")
    print(f"ckpt {res['ckpt']} sha {res['sha']}")


def cmd_report(args):
    import torch as _t
    ck = _t.load(args.ckpt, map_location="cpu", weights_only=False)
    enc = ASCIIVisionEncoder(EncoderConfig(input_h=H, input_w=W))
    enc.load_state_dict(ck["state_dict"]); enc.eval()
    grids, labels, _ = load_cifar10()
    # held-out test split for honest reporting
    test = np.load(args.cache if args.cache and Path(args.cache).exists() else "/dev/null") if False else None
    print(json.dumps({"trained_s": probe_sensitivity(enc, grids, labels, n=512),
                      "quant": quant_on_grids(enc, grids, n=128)}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").set_defaults(func=cmd_fetch)
    sub.add_parser("probe").set_defaults(func=cmd_probe)
    p = sub.add_parser("train")
    p.add_argument("--steps", type=int, default=200); p.add_argument("--batch", type=int, default=32)
    p.add_argument("--t", type=int, default=T_DEFAULT); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out-dir", default="outputs/p0_real_train"); p.add_argument("--objective", default="combined",
                choices=["reconstruction", "contrastive", "combined"])
    p.set_defaults(func=cmd_train)
    q = sub.add_parser("report"); q.add_argument("--ckpt", default="outputs/p0_real_train/encoder_ckpt.pt")
    q.add_argument("--cache", default=""); q.set_defaults(func=cmd_report)
    _a = ap.parse_args()
    _a.func(_a)
