"""CLI patch: adds industry-fetch, train-local, optimize-bench subcommands.

Import: from ascii_video_encoder.cli_extended_patch import register
"""

from __future__ import annotations


def register(p):
    import argparse

    # --- Industry dataset fetch ---
    p_ind = p.add_parser("industry-fetch", help="Fetch industry dataset (CIFAR etc.) or list catalog")
    p_ind.add_argument("--name", default="cifar10", help="cifar10|cifar100|mnist|fashionmnist|stl10|coco_val|hmdb51|ucf101|flickr30k|screenspot|list")
    p_ind.add_argument("--root", default="./data")
    p_ind.set_defaults(func=_do_industry_fetch)

    # --- Local training ---
    p_train_local = p.add_parser("train-local", help="House local training pipeline (industry-aware, receipted)")
    p_train_local.add_argument("--steps", type=int, default=200)
    p_train_local.add_argument("--batch", type=int, default=16)
    p_train_local.add_argument("--height", type=int, default=48)
    p_train_local.add_argument("--width", type=int, default=120)
    p_train_local.add_argument("--t", type=int, default=8, help="T frames per clip")
    p_train_local.add_argument("--objective", default="combined", choices=["reconstruction", "contrastive", "combined"])
    p_train_local.add_argument("--dataset", default="cifar10")
    p_train_local.add_argument("--use-industry", action="store_true", help="Use real industry pixels if cached")
    p_train_local.add_argument("--lr", type=float, default=1e-3)
    p_train_local.add_argument("--wd", type=float, default=1e-4)
    p_train_local.add_argument("--seed", type=int, default=42)
    p_train_local.add_argument("--out-dir", default="outputs/local_train")
    p_train_local.add_argument("--eval-every", type=int, default=50)
    p_train_local.add_argument("--optim", default="adamw_cosine")
    p_train_local.set_defaults(func=_do_train_local)

    # --- Optimize bench ---
    p_opt = p.add_parser("optimize-bench", help="Run full optimization benchmark (grid bypass, quant, STTF, onnx, codec)")
    p_opt.add_argument("--height", type=int, default=48)
    p_opt.add_argument("--width", type=int, default=120)
    p_opt.add_argument("--out", default="study_resources/benchmark_opt.json")
    p_opt.set_defaults(func=_do_optimize_bench)

    # --- Industry batch preview ---
    p_batch = p.add_parser("industry-batch", help="Preview industry batch converted to ASCII")
    p_batch.add_argument("--name", default="cifar10")
    p_batch.add_argument("--n", type=int, default=4)
    p_batch.add_argument("--height", type=int, default=24)
    p_batch.add_argument("--width", type=int, default=80)
    p_batch.set_defaults(func=_do_industry_batch)


def _do_industry_fetch(args):
    import json as _json
    from .datasets_industry import industry_catalog_summary, fetch_industry_dataset, INDUSTRY_FETCHERS
    if args.name == "list":
        print(_json.dumps(industry_catalog_summary(), indent=2, default=str))
        return
    res = fetch_industry_dataset(args.name, root=args.root)
    print(_json.dumps(res, indent=2, default=str))
    if res.get("status") in ("downloaded",):
        print(f"OK {args.name} -> {args.root}")
    elif res.get("status") == "unknown":
        print(f"Unknown dataset '{args.name}'. Known: {list(INDUSTRY_FETCHERS.keys())}")
    else:
        print(f"Status {res.get('status')} — see code hint in catalog")
        print(f"URL: {res.get('url','')}")


def _do_train_local(args):
    import json as _json
    from .train_local import train_local
    res = train_local(
        steps=args.steps,
        batch=args.batch,
        H=args.height,
        W=args.width,
        T=args.t,
        objective=args.objective,
        dataset=args.dataset,
        seed=args.seed,
        lr=args.lr,
        wd=args.wd,
        use_industry=args.use_industry,
        out_dir=args.out_dir,
        eval_every=args.eval_every,
        seed_optim=args.optim,
    )
    print(_json.dumps({k: v for k, v in res.items() if k not in ("losses",)}, indent=2, default=str))
    # print last losses
    losses = res.get("losses", [])[-5:]
    for l in losses:
        print(f" step {l['step']} loss {l['loss']:.4f} lr {l.get('lr',0):.2e}")
    print(f"best {res.get('best_loss')} embed {res.get('embed_shape')} device {res.get('device')} cache {res.get('cache_status')} sha {res.get('sha')}")


def _do_optimize_bench(args):
    import json as _json
    import pathlib
    from .optimize import run_full_benchmark
    r = run_full_benchmark(H=args.height, W=args.width)
    print(_json.dumps(r, indent=2, default=str))
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(_json.dumps(r, indent=2, default=str))
        print(f"wrote {args.out}")


def _do_industry_batch(args):
    import json as _json
    from .datasets_industry import load_industry_batch
    batch = load_industry_batch(args.name, n=args.n, H=args.height, W=args.width, root="./data")
    print(_json.dumps({"name": args.name, "status": batch["status"], "n": len(batch["mats"]), "H": args.height, "W": args.width, "labels": batch.get("labels", [])[:args.n]}, indent=2))
