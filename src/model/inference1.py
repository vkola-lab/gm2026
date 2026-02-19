'''
    File name: inference1.py
    Date created: Nov/2025
    Objective:
    Run inference on the single- or dual- modality model (a/b/c/d).
'''

import os
import sys
import json
import gc
import argparse
from typing import Any, Dict, Tuple, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

# relative imports
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from transformer import Transformer
from dataset.data_helper import load_paired_data, read_gene
from utils.helper import (
    compute_pos_weight_from_loader,
    get_zscore_stats,
    to_jsonable,
    _as_dense_list,
    _safe_concat,
)



def build_device(cuda_loc: int) -> torch.device:
    if torch.cuda.is_available():
        torch.cuda.set_device(cuda_loc)
        return torch.device(f"cuda:{cuda_loc}")
    return torch.device("cpu")


def make_con_name(config: Dict[str, Any], sort_keys: bool = True) -> str:
    items = sorted(config.items()) if sort_keys else config.items()
    return "_".join(f"{k}_{v}" for k, v in items)


def infer_model_name(mask_gene: bool, mask_wsi: bool) -> str:
    if mask_gene:
        if not mask_wsi:
            return "WSI"
        raise ValueError("mask_gene=True and mask_wsi=True is not supported.")
    if mask_wsi:
        return "GE"
    return "WSI_GE"


def build_inputs(data, mask_gene: bool, mask_wsi: bool) -> Tuple[Dict[str, Any], Dict[str, bool], Dict[str, bool]]:

    if mask_gene and mask_wsi:
        raise ValueError("mask_gene=True and mask_wsi=True is not supported.")

    x = {
        "gene": None if mask_gene else data,
        "WSI":  None if mask_wsi else data,
    }
    mask = {"gene": bool(mask_gene), "WSI": bool(mask_wsi)}
    skip_embedding = {"gene": False, "WSI": False}

    return x, mask, skip_embedding


def scenario_key(mask_gene: bool, mask_wsi: bool) -> str:
    if mask_gene and mask_wsi:
        raise ValueError("mask_gene=True and mask_wsi=True is not supported.")
    if mask_gene and (not mask_wsi):
        return "WSI_only"
    if (not mask_gene) and mask_wsi:
        return "GE_only"
    return "WSI_GE"



@torch.no_grad()
def infer_one_fold(
    model: nn.Module,
    loader,
    mask_gene: bool,
    mask_wsi: bool,
):
    model.eval()
    pred_list: List[torch.Tensor] = []
    label_list: List[torch.Tensor] = []
    emb_list: List[torch.Tensor] = []

    for data in loader:
        
        x, mask, skip_embedding = build_inputs(data, mask_gene, mask_wsi)
        emb, pred, label, loss = model(x, mask, skip_embedding, return_out_emb=True)

        dense_embs = _as_dense_list(emb)
        if not dense_embs:
            raise ValueError("Model returned empty embeddings (emb).")
        emb_cat = _safe_concat(dense_embs)
        emb_list.append(emb_cat.detach().cpu())

        logits = pred["is_positive"].detach().cpu()
        probs = torch.sigmoid(logits)
        pred_list.append(probs)
        label_list.append(label.detach().cpu())

    preds = torch.cat(pred_list, dim=0) if pred_list else torch.empty(0)
    labels = torch.cat(label_list, dim=0) if label_list else torch.empty(0)
    embs = torch.cat(emb_list, dim=0) if emb_list else torch.empty(0)
    return preds, labels, embs


def parse_args() -> argparse.Namespace:

    p = argparse.ArgumentParser("Inference on the single- or dual- modality model (a/b/c/d).")

    # device
    p.add_argument("--cuda-loc", type=int, default=0)

    # data
    p.add_argument("--root", type=str, required=True, help="paired data root")
    p.add_argument("--gene-dir", type=str, default=None, help="Gene data dir (internal cohorts; also used for z-score stats)")
    p.add_argument("--ext-gene-dir", type=str, default=None, help="Gene data dir for external test cohort")
    p.add_argument("--img-dir", type=str, default=None)
    p.add_argument("--n-fold", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)

    # modalities / masks
    p.add_argument("--mask-gene", action="store_true")
    p.add_argument("--mask-wsi", action="store_true")

    # testing mode
    p.add_argument("--external", action="store_true", help="Run external testing instead of internal")
    p.add_argument("--decamp", action="store_true", help="Use DECAMP external test set (requires --external)")

    # feature model
    p.add_argument("--feat-model", type=str, default="uni")
    p.add_argument("--dim", type=int, default=None)

    # model
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--nenc", type=int, default=1)
    p.add_argument("--n-cluster", type=int, default=20)
    p.add_argument("--use-token-norm", action="store_true")

    # training-config args (for reconstructing con_name)
    p.add_argument("--acm-steps", type=int, default=2)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--mdrop", type=float, default=0.3)

    # checkpoint
    p.add_argument(
        "--ckpt-dir",
        type=str,
        default=None,
        help="Optional. If set, use this directory containing fold_{i}_best.pt.",
    )
    p.add_argument(
        "--ckpt-root",
        type=str,
        default="../ckpt",
        help="Used only when --ckpt-dir is not provided.",
    )
    p.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional override for con_name (used only when --ckpt-dir is not provided).",
    )
    p.add_argument(
        "--sort-config-keys",
        action="store_true",
        help="Deterministic con_name inference by sorting config keys.",
    )

    # output
    p.add_argument("--out-dir", type=str, default=None, help="Where to save outputs; default is ckpt-dir")
    p.add_argument("--save-npy", action="store_true", help="Save per-fold preds/labels/embs as .npy")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = build_device(args.cuda_loc)

    feat_dim = {"uni": 1024, "ctrans": 768, "simclr": 512}
    if args.feat_model not in feat_dim and args.dim is None:
        raise ValueError(f"Unknown feat-model '{args.feat_model}'. Provide --dim to override.")
    dim = args.dim if args.dim is not None else feat_dim[args.feat_model]

    if args.ckpt_dir is None:
        model_name = infer_model_name(args.mask_gene, args.mask_wsi)

        config = {
            "batch": int(args.batch_size * args.acm_steps),
            "dmodel": args.d_model,
            "nhead": args.nhead,
            "nenc": args.nenc,
            "cluster": args.n_cluster,
            "lr": args.lr,
            "wd": args.weight_decay,
            "epoch": args.epochs,
            "mdrop": args.mdrop,
        }
        con_name = args.run_name if args.run_name else make_con_name(config, sort_keys=args.sort_config_keys)
        ckpt_dir = os.path.join(args.ckpt_root, model_name, con_name)
    else:
        ckpt_dir = args.ckpt_dir

    out_dir = args.out_dir if args.out_dir else ckpt_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"[run] ckpt_dir={ckpt_dir}")
    print(f"[run] out_dir={out_dir}")
    print(f"[run] device={device}")

    # data loaders
    # For internal testing, always pass gene_dir/img_dir — masking happens in the
    # model, not in the data loader. For external testing, pass None for the masked
    # modality so load_paired_data routes to the correct single-modality branch
    # (external cohorts may not have all modalities available).
    if args.external:
        test_gene_dir = None if args.mask_gene else args.ext_gene_dir
        test_img_dir  = None if args.mask_wsi  else args.img_dir
    else:
        test_gene_dir = args.gene_dir
        test_img_dir  = args.img_dir
    test_loader = load_paired_data(
        args.root, test_gene_dir, test_img_dir, args.n_fold, dim, args.batch_size,
        train=False, external=args.external, decamp=args.decamp,
    )
    train_loader, _ = load_paired_data(
        args.root, args.gene_dir, args.img_dir, args.n_fold, dim, args.batch_size
    )
    gene_train_loader, _ = read_gene(args.gene_dir, batch_size=args.batch_size)
    train_means, train_stds = get_zscore_stats(gene_train_loader)

    fold_metrics: List[Dict[str, Any]] = []
    
    scenario = scenario_key(args.mask_gene, args.mask_wsi)
    if scenario == "WSI_GE":
        infer_views = [
            ("both", False, False),
            ("wsi",  True,  False),  # gene masked
            ("gene", False, True),   # wsi masked
        ]
    else:
        infer_views = [("default", args.mask_gene, args.mask_wsi)]

    preds_by_key: Dict[Tuple[int, str], np.ndarray] = {}
    labels_by_key: Dict[Tuple[int, str], np.ndarray] = {}
    
    for fold in range(args.n_fold):
        print(f"\nRunning Fold {fold} Model...")

        ckpt_path = os.path.join(ckpt_dir, f"fold_{fold}_best.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

        torch.cuda.empty_cache()

        pos_weight, pos_cnt, neg_cnt = compute_pos_weight_from_loader(train_loader[fold], device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")

        model = Transformer(
            src_modalities={
                "gene": {"type": "numerical", "shape": [200]},
                "WSI": {"type": "imaging", "shape": [dim]},
            },
            tgt_modalities={"is_positive": {"type": "categorical", "num_categories": 2}},
            d_model=args.d_model,
            nhead=args.nhead,
            num_encoder_layers=args.nenc,
            device=device,
            n_cluster=args.n_cluster,
            criterion=criterion,
            use_token_norm=args.use_token_norm,
            train_mean=train_means[fold],
            train_std=train_stds[fold],
        ).to(device)

        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state, strict=True)
        model.eval()

        fold_view_metrics = []

        for view_name, m_gene, m_wsi in infer_views:

            preds, labels, embs = infer_one_fold(model, test_loader[fold], m_gene, m_wsi)
            preds_np = preds.cpu().numpy()
            labels_np = labels.cpu().numpy()

            key = (fold, view_name)
            preds_by_key[key] = preds_np
            labels_by_key[key] = labels_np

            y1 = np.asarray(labels_np).reshape(-1)
            p1 = np.asarray(preds_np).reshape(-1)
            try:
                auc_score = float(roc_auc_score(y1, p1))
            except Exception:
                auc_score = float("nan")

            fold_view_metrics.append(
                {
                    "fold": fold,
                    "view": view_name,
                    "mask_gene": bool(m_gene),
                    "mask_wsi": bool(m_wsi),
                    "ckpt_path": ckpt_path,
                    "test_auc": auc_score,
                    "n": int(len(labels_np)),
                }
            )
            print(f"Fold {fold} [{view_name}] test AUC: {auc_score:.4f}")

            if args.save_npy:
                np.save(os.path.join(out_dir, f"fold_{fold}_{view_name}_test_pred.npy"), preds_np)
                np.save(os.path.join(out_dir, f"fold_{fold}_{view_name}_test_label.npy"), labels_np)
                np.save(os.path.join(out_dir, f"fold_{fold}_{view_name}_test_emb.npy"), embs.cpu().numpy())

        fold_metrics.extend(fold_view_metrics)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # ROC curve bundle
    roc_bundle = []
    for (fold, view) in sorted(preds_by_key.keys()):
        key = (fold, view)
        p = preds_by_key[key]
        y = labels_by_key.get(key, None)
        if y is None or p is None or len(y) == 0 or len(p) == 0:
            roc_bundle.append({"fold": fold, "view": view, "fpr": None, "tpr": None, "thr": None})
            continue

        # roc_curve expects 1D arrays
        y1 = np.asarray(y).reshape(-1)
        p1 = np.asarray(p).reshape(-1)

        try:
            fpr, tpr, thr = roc_curve(y1, p1)
            roc_bundle.append({"fold": fold, "view": view, "fpr": fpr, "tpr": tpr, "thr": thr})
        except Exception:
            roc_bundle.append({"fold": fold, "view": view, "fpr": None, "tpr": None, "thr": None})
    
    # export to JSON
    summary = {
        "fold_metrics": fold_metrics,
        "roc": roc_bundle,
        "meta": {
            "n_folds": args.n_fold,
            "views": sorted({item.get("view", "default") for item in fold_metrics}),
            "mask_gene": bool(args.mask_gene),
            "mask_wsi": bool(args.mask_wsi),
        },
    }
    view_str = infer_model_name(args.mask_gene, args.mask_wsi)
    trained_model = os.path.basename(os.path.dirname(ckpt_dir))
    test_mode = "external" if args.external else "internal"
    if trained_model == "WSI_GE":
        out_fname = f"inference_summary_WSI_GE_{test_mode}_{view_str}.json"
    else:
        out_fname = f"inference_summary_{view_str}_{test_mode}.json"
    out_path = os.path.join(out_dir, out_fname)
    with open(out_path, "w") as f:
        json.dump(to_jsonable(summary), f, indent=2)

    print(f"\n[done] wrote inference summary to: {out_path}")


if __name__ == "__main__":
    main()