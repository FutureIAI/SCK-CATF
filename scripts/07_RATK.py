"""RATK: Rate-Aware Trend-Koopman training and evaluation.

Loads the pretrained contractive Koopman backbone
(``scripts/06_Backbone_Pretrain.py``), attaches the direction-conditioned
trend module (``models/ratk.py``), and jointly fine-tunes both for 3 epochs
using the locked causal protocol.  The trend state does not enter the latent
propagation path; it acts on strong/weak-descent operator selection and output
fusion, with asymmetric falling/rising gains and a soft rate cone.

Dataset-specific operating points are read from ``configs/ratk_defaults.py``;
command-line flags can override them for local experiments.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from configs.ratk_defaults import DATASET_CONFIG, TRAIN_CONFIG
from models.ratk import RATKModel
import ratk_backbone


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("xjtu", "phm"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--epochs", type=int, default=TRAIN_CONFIG["epochs"])
    parser.add_argument("--batch", type=int, default=TRAIN_CONFIG["batch_size"])
    parser.add_argument("--seq", type=int, default=TRAIN_CONFIG["sequence_length"])
    parser.add_argument("--stride", type=int, default=TRAIN_CONFIG["stride"])
    parser.add_argument("--lr-backbone", type=float, default=None)
    parser.add_argument("--lr-head", type=float, default=TRAIN_CONFIG["lr_head"])
    parser.add_argument("--aux-weight", type=float, default=TRAIN_CONFIG["aux_weight"])
    parser.add_argument("--monotone-output-weight", type=float,
                        default=TRAIN_CONFIG["monotone_output_weight"])
    parser.add_argument("--rate-lambda", type=float, default=None)
    parser.add_argument("--up-consistency-weight", type=float,
                        default=TRAIN_CONFIG["up_consistency_weight"])
    parser.add_argument("--init-decrease", type=float,
                        default=TRAIN_CONFIG["init_decrease"])
    parser.add_argument("--init-increase", type=float,
                        default=TRAIN_CONFIG["init_increase"])
    parser.add_argument("--init-blend", type=float, default=None)
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def build_sequences(windows_by_bearing, seq, stride):
    xs, ys, cs = [], [], []
    for bearing, (x, y) in windows_by_bearing.items():
        n = len(y)
        cid = int(bearing.split("_")[0].replace("Bearing", "")) - 1
        for start in range(0, max(n - seq + 1, 1), stride):
            end = start + seq
            xs.append(x[start:end])
            ys.append(y[start:end])
            cs.append(cid)
    return np.stack(xs), np.stack(ys), np.array(cs, dtype=np.int64)


def main() -> None:
    args = parse_args()
    cfg = DATASET_CONFIG[args.dataset]
    if args.lr_backbone is None:
        args.lr_backbone = cfg["lr_backbone"]
    if args.init_blend is None:
        args.init_blend = cfg["init_blend"]
    if args.rate_lambda is None:
        args.rate_lambda = cfg["rate_lambda"]

    torch.manual_seed(args.seed + 7919)
    torch.cuda.manual_seed_all(args.seed + 7919)
    np.random.seed(args.seed + 7919)

    features_dir, train_bearings, test_bearings, seq_len, _, hold = (
        ratk_backbone.dataset_paths(args.dataset)
    )
    output_root = args.output_root or os.path.join(
        ROOT, "outputs", "ratk", f"{args.dataset}_s{args.seed}"
    )
    os.makedirs(output_root, exist_ok=True)

    backbone, spec, ckpt_path = ratk_backbone.load_backbone(
        args.dataset, args.seed, args.device
    )
    norm_path = os.path.join(os.path.dirname(ckpt_path), "normalization_state.npz")
    norm = np.load(norm_path)
    mean, scale = norm["mean_"], norm["scale_"]
    scale = np.where(np.abs(scale) < 1e-8, 1.0, scale)

    model = RATKModel(
        backbone,
        hidden=16,
        init_decrease=args.init_decrease,
        init_increase=args.init_increase,
        init_blend=args.init_blend,
    ).to(args.device)
    model.train()
    print(
        f"RATK parameters: {sum(p.numel() for p in model.parameters())} "
        f"(backbone {sum(p.numel() for p in model.backbone.parameters())}, "
        f"trend {sum(p.numel() for p in model.trend.parameters())})",
        flush=True,
    )

    train_windows = {
        bearing: ratk_backbone.prepare_bearing(
            features_dir, bearing, spec, mean, scale, hold
        )
        for bearing in train_bearings
    }
    test_windows = {
        bearing: ratk_backbone.prepare_bearing(
            features_dir, bearing, spec, mean, scale, hold
        )
        for bearing in test_bearings
    }
    x_train, y_train, c_train = build_sequences(train_windows, args.seq, args.stride)
    print("end-to-end sequences", x_train.shape, "checkpoint", ckpt_path, flush=True)

    backbone_params = [
        p for name, p in model.named_parameters() if not name.startswith("trend.")
    ]
    head_params = list(model.trend.parameters())
    optimizer = torch.optim.Adam([
        {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 5e-4},
        {"params": head_params, "lr": args.lr_head, "weight_decay": 1e-4},
    ])

    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(x_train))
        total = 0.0
        for start in range(0, len(order), args.batch):
            idx = torch.tensor(order[start:start + args.batch])
            xb = torch.tensor(x_train[idx], dtype=torch.float32, device=args.device)
            yb = torch.tensor(y_train[idx], dtype=torch.float32, device=args.device)
            cb = torch.tensor(c_train[idx], dtype=torch.long, device=args.device)
            batch, steps = xb.shape[0], xb.shape[1]
            flat_x = xb.reshape(batch * steps, *xb.shape[2:])
            z_flat = model.encode_observations(flat_x)
            z_windows = z_flat.reshape(batch, steps, xb.shape[2], -1)
            pred, _ = model.forward_sequence(z_windows, cond_ids=cb)
            rul_loss = F.smooth_l1_loss(pred.reshape(-1), yb.reshape(-1))
            loss = rul_loss
            if args.monotone_output_weight > 0.0 and pred.shape[1] > 1:
                rate_rise = F.relu(
                    pred[:, 1:] - args.rate_lambda * pred[:, :-1]
                )
                loss = loss + args.monotone_output_weight * rate_rise.mean()
            reconstruction = model.decoder(z_flat)
            one_step = model.decoder(model.transition(z_flat[:, :-1], steps=1))
            aux_inputs = {
                "latent_states": z_flat,
                "input_features": flat_x,
                "reconstruction": reconstruction,
                "one_step_prediction": one_step,
            }
            aux = model.compute_auxiliary_loss(aux_inputs)
            if args.up_consistency_weight > 0.0:
                up_matrix = model.get_up_matrix()
                up_loss = z_flat.new_zeros(())
                for horizon in range(1, min(3, z_flat.shape[1] - 1) + 1):
                    rolled = z_flat[:, :-horizon]
                    for _ in range(horizon):
                        rolled = torch.einsum("bti,ji->btj", rolled, up_matrix)
                    up_loss = up_loss + F.smooth_l1_loss(
                        rolled, z_flat[:, horizon:].detach()
                    )
                aux = aux + args.up_consistency_weight * up_loss
            loss = loss + args.aux_weight * aux
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        print(f"epoch {epoch}: loss {total / len(x_train):.6f}", flush=True)

    model.eval()
    rmses = []
    with torch.no_grad():
        for bearing in test_bearings:
            x, y = test_windows[bearing]
            xb = torch.tensor(x, dtype=torch.float32, device=args.device).unsqueeze(0)
            state = None
            preds = []
            for start in range(0, xb.shape[1], args.chunk):
                chunk = xb[:, start:start + args.chunk]
                z = model.encode_observations(
                    chunk.reshape(-1, *chunk.shape[2:])
                ).reshape(1, chunk.shape[1], chunk.shape[2], -1)
                cond_id = int(bearing.split("_")[0].replace("Bearing", "")) - 1
                out, state = model.forward_sequence(
                    z,
                    cond_ids=torch.tensor([cond_id], device=args.device),
                    initial_state=state,
                )
                preds.append(out)
            pred = torch.cat(preds, dim=1).reshape(-1).cpu().numpy()
            rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
            rmses.append(rmse)
            np.savez(
                os.path.join(output_root, f"{bearing}_pred.npz"),
                predictions=pred,
                true_values=y,
            )
            print(bearing, "RMSE", round(rmse, 6), flush=True)
    print(f"RATK test macro RMSE: {np.mean(rmses):.6f}", flush=True)
    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
            "test_rmse": rmses,
        },
        os.path.join(output_root, "end_to_end.pt"),
    )


if __name__ == "__main__":
    main()
