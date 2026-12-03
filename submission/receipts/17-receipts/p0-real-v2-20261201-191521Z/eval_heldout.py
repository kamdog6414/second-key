"""Held-out eval on a checkpoint: train split vs test_batch, n=512, BT.601->48x120."""
import json, sys
sys.path.insert(0, "/Users/yourfirstmemory/lab")
import torch, numpy as np
from ascii_video_encoder.encoder import ASCIIVisionEncoder, EncoderConfig
from p0_cifar_real import load_cifar10, probe_sensitivity, quant_on_grids, H, W

ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "outputs/p0_real_train/encoder_ckpt.pt"
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
enc = ASCIIVisionEncoder(EncoderConfig(input_h=H, input_w=W, spatial_dim=64, hidden_dim=128, embed_dim=128, dropout=0.1))
enc.load_state_dict(ck["state_dict"]); enc.eval()
print(f"loaded {ckpt_path}")

grids_tr, labels_tr, _ = load_cifar10(split_train=True, max_n=512)
grids_te, labels_te, _ = load_cifar10(split_train=False, max_n=512)
s_tr = probe_sensitivity(enc, grids_tr, labels_tr, n=512)
s_te = probe_sensitivity(enc, grids_te, labels_te, n=512)
q_tr = quant_on_grids(enc, grids_tr, n=64)
q_te = quant_on_grids(enc, grids_te, n=64)
print("TRAIN_512 " + json.dumps(s_tr))
print("TEST_512 " + json.dumps(s_te))
print("TRAIN_QUANT grid_int8_cos_mean=" + str(q_tr["direct_grid_quant"]["grid_int8_cos_mean"]) + " weight=" + str(q_tr["int8_export_validate"].get("weight_int8_cos")))
print("TEST_QUANT grid_int8_cos_mean=" + str(q_te["direct_grid_quant"]["grid_int8_cos_mean"]) + " weight=" + str(q_te["int8_export_validate"].get("weight_int8_cos")))
print("TRAIN_Q " + json.dumps(q_tr["direct_grid_quant"]))
print("TEST_Q " + json.dumps(q_te["direct_grid_quant"]))
