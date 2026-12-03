"""Phase 4: Training & Alignment

Dataset pairing: synthetic pairs from standard video -> ASCII via Phase 1 ramp
Objective: contrastive (CLIP/SigLIP) or reconstruction loss

Provides:
- Synthetic dataset generator (no external download needed)
- Reconstruction loss (decode via simple upsampling stub)
- Contrastive loss (InfoNCE)
- Training loop runnable with torch or fallback (hash training is no-op but records loss)

No heavy dataset download; uses cathedral/vault ascii grids as base video.
"""
from __future__ import annotations
import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Sequence

try:
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
    TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    F = None  # type: ignore
    TORCH_AVAILABLE = False

from .ascii_codec import ASCIICodec, CHARSET_DENSITY
from .ascii_renderer import RenderConfig

# --- Synthetic dataset ---
def frames_from_video_mats(mats, codec: ASCIICodec):
    return [codec.matrix_to_frame_str(m) for m in mats]

def synthetic_video_pair(seed: int = 0, H: int = 24, W: int = 80, T: int = 16, style: str = "cathedral"):
    """Generate synthetic paired data: ASCII strings + float mats.
    Styles: cathedral (arch), vault (rect), wave (sin), random

    Deterministic per seed.
    """
    codec = ASCIICodec(height=H, width=W, charset=CHARSET_DENSITY)
    rnd = random.Random(seed)
    frames = []
    mats = []
    for t in range(T):
        prog = t / max(1, T-1)
        mat = [[0.0]*W for _ in range(H)]
        for r in range(H):
            for c in range(W):
                # spatial fields
                # base cathederal-like arch: sin waves
                x = c / W
                y = r / H
                # arch: distance to ellipse etc.
                dx = abs(x - 0.5)
                dy = (y - 0.3)
                arch = math.exp(-dx*8) * math.exp(- (y-0.2)**2 * 6) if y < 0.7 else 0
                # vault rect block
                vault = 1.0 if (0.2 < x < 0.8 and 0.3 < y < 0.7) else 0.0
                # wave interference
                wave = 0.5 + 0.5*math.sin( (x*6 + prog*3 + y*2) * math.pi)
                if style == "cathedral":
                    v = 0.4*arch + 0.3*vault + 0.2*wave
                elif style == "vault":
                    v = 0.6*vault + 0.25*wave + 0.1*arch
                elif style == "wave":
                    v = wave
                else:
                    v = rnd.random()*0.6 + 0.2*vault
                v = max(0.0, min(1.0, v + (rnd.random()-0.5)*0.04))
                mat[r][c] = v
        mats.append(mat)
        frames.append(codec.matrix_to_frame_str(mat))
    return frames, mats

def build_pair_dataset(num_pairs: int = 4, H: int = 24, W: int = 80, T: int = 12) -> List[dict]:
    """Build list of dicts {ascii_frames, mat_target, clip_embed (fake), seed}"""
    pairs = []
    styles = ["cathedral","vault","wave","random"]
    for i in range(num_pairs):
        frames, mats = synthetic_video_pair(seed=i*17+3, H=H, W=W, T=T, style=styles[i%len(styles)])
        # fake CLIP embedding: hash of average
        # use same encoder fallback mean pooling to simulate frozen SigLIP
        rng = random.Random(i*31)
        clip_embed = [rng.uniform(-1,1) for _ in range(128)]
        pairs.append({
            "idx": i,
            "ascii_frames": frames,
            "mats": mats,
            "clip_embed": clip_embed,
            "style": styles[i%len(styles)],
        })
    return pairs

# --- Training objectives ---
if TORCH_AVAILABLE:
    def reconstruction_loss(pred_mats: "torch.Tensor", target_mats: "torch.Tensor") -> "torch.Tensor":
        """MSE between predicted and target normalized grids."""
        return F.mse_loss(pred_mats, target_mats)

    def contrastive_loss(emb_a: "torch.Tensor", emb_b: "torch.Tensor", temperature: float = 0.07) -> "torch.Tensor":
        """InfoNCE: align ascii embeddings with frozen clip embeddings.
        emb_a, emb_b: (B, D) L2 normalized.
        """
        # normalize
        emb_a = F.normalize(emb_a, dim=-1)
        emb_b = F.normalize(emb_b, dim=-1)
        # similarity matrix (B,B)
        sim = emb_a @ emb_b.T / temperature  # B x B
        # positive is diagonal
        labels = torch.arange(sim.size(0), device=sim.device)  # type: ignore
        loss_a = F.cross_entropy(sim, labels)
        loss_b = F.cross_entropy(sim.T, labels)
        return (loss_a + loss_b) * 0.5

    class TinyDecoder(torch.nn.Module):  # type: ignore
        """Lightweight decoder for reconstruction objective: embed -> HxW grid."""
        def __init__(self, embed_dim: int = 128, H: int = 24, W: int = 80):
            super().__init__()
            self.H = H
            self.W = W
            self.net = torch.nn.Sequential(
                torch.nn.Linear(embed_dim, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, H*W),
                torch.nn.Sigmoid(),
            )
        def forward(self, emb):
            out = self.net(emb)
            return out.view(-1, self.H, self.W)

    def train_step_torch(encoder, decoder, batch_mats, batch_clip_embeds, opt, loss_type: str = "reconstruction"):
        """One training step. batch_mats: list of (T,H,W) python nested or tensor."""
        encoder.train()
        if decoder is not None:
            decoder.train()
        # to tensor
        if isinstance(batch_mats[0], list):
            tensor_mats = torch.tensor(batch_mats, dtype=torch.float32)  # B,T,H,W
        else:
            tensor_mats = batch_mats
        opt.zero_grad()
        emb = encoder(tensor_mats)  # B, embed_dim
        if loss_type == "reconstruction" and decoder is not None:
            # decode mean mat
            target_mean = tensor_mats.mean(dim=1)  # B,H,W
            pred = decoder(emb)
            loss = reconstruction_loss(pred, target_mean)
        elif loss_type == "contrastive":
            if isinstance(batch_clip_embeds[0], list):
                clip_t = torch.tensor(batch_clip_embeds, dtype=torch.float32)
            else:
                clip_t = batch_clip_embeds
            loss = contrastive_loss(emb, clip_t)
        else:
            # combined
            if decoder is not None:
                target_mean = tensor_mats.mean(dim=1)
                pred = decoder(emb)
                loss_recon = reconstruction_loss(pred, target_mean)
                if isinstance(batch_clip_embeds[0], list):
                    clip_t = torch.tensor(batch_clip_embeds, dtype=torch.float32)
                else:
                    clip_t = batch_clip_embeds
                loss_cont = contrastive_loss(emb, clip_t) if clip_t is not None else torch.tensor(0.0)
                loss = 0.5*loss_recon + 0.3*loss_cont
            else:
                loss = contrastive_loss(emb, torch.randn_like(emb))
        loss.backward()
        opt.step()
        return float(loss.detach().cpu())

else:
    def reconstruction_loss(pred, target) -> float:
        # fallback python mse
        s = 0.0
        n = 0
        for r in range(len(target)):
            for c in range(len(target[0])):
                diff = float(pred[r][c]) - float(target[r][c])
                s += diff*diff
                n += 1
        return s / max(1,n)

    def contrastive_loss(emb_a, emb_b, temperature: float = 0.07) -> float:
        # InfoNCE fallback: no gradient, report cosine gap
        import math
        def cosine(a,b):
            dot = sum(x*y for x,y in zip(a,b))
            na = math.sqrt(sum(x*x for x in a)) or 1.0
            nb = math.sqrt(sum(y*y for y in b)) or 1.0
            return dot/(na*nb)
        n = min(len(emb_a), len(emb_b))
        if n == 0:
            return 0.0
        pos = [cosine(emb_a[i], emb_b[i]) for i in range(n)]
        mean_pos = sum(pos)/len(pos)
        return max(0.0, 1.0 - mean_pos)

def train_demo(num_steps: int = 3, H: int = 24, W: int = 80, T: int = 8) -> dict:
    """Runnable demo that works with or without torch."""
    dataset = build_pair_dataset(num_pairs=4, H=H, W=W, T=T)
    log = []
    if TORCH_AVAILABLE:
        from .encoder import ASCIIVisionEncoder, EncoderConfig
        cfg = EncoderConfig(input_h=H, input_w=W, spatial_dim=64, hidden_dim=64, embed_dim=128)
        encoder = ASCIIVisionEncoder(cfg)  # type: ignore
        decoder = TinyDecoder(embed_dim=128, H=H, W=W)  # type: ignore
        opt = torch.optim.Adam(list(encoder.parameters())+list(decoder.parameters()), lr=1e-3)  # type: ignore
        for step in range(num_steps):
            batch_mats = [p["mats"] for p in dataset]
            batch_clip = [p["clip_embed"] for p in dataset]
            # need tensors
            tensor_mats = torch.tensor(batch_mats, dtype=torch.float32)  # type: ignore
            clip_t = torch.tensor(batch_clip, dtype=torch.float32)  # type: ignore
            loss = train_step_torch(encoder, decoder, tensor_mats, clip_t, opt, loss_type="reconstruction" if step%2==0 else "contrastive")  # type: ignore
            log.append({"step": step, "loss": loss})
            print(f"step {step} loss {loss:.4f}")
        # final embed check
        with torch.no_grad():  # type: ignore
            dummy = torch.randn(2, T, H, W)  # type: ignore
            out = encoder(dummy)
        return {"backend": "torch", "losses": log, "embed_shape": tuple(out.shape), "dataset": len(dataset)}
    else:
        from .encoder import NumpyFallbackEncoder, EncoderConfig
        cfg = EncoderConfig(input_h=H, input_w=W)
        enc = NumpyFallbackEncoder(cfg)
        for step in range(num_steps):
            total = 0.0
            for p in dataset:
                emb = enc.encode_mats(p["mats"])
                # contrastive vs clip_embed stub
                loss = contrastive_loss([emb], [p["clip_embed"]])
                total += loss
            mean = total / max(1, len(dataset))
            log.append({"step": step, "loss": mean})
            print(f"step {step} loss {mean:.4f} (fallback no grad)")
        # dummy check
        mats = dataset[0]["mats"]
        emb = enc.encode_mats(mats)
        return {"backend": "numpy_fallback", "losses": log, "embed_shape": (1, len(emb)), "dataset": len(dataset)}
