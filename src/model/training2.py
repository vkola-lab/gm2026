'''
    File name: training2.py
    Date created: Nov/2025
    Objective:
    Train the flexible fusion model.
'''

import os
import sys
import json
import gc
import argparse
from typing import Any, Dict, Tuple, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import SequentialLR, LambdaLR, CosineAnnealingLR
from sklearn.metrics import roc_auc_score

# relative imports
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from transformer import Transformer
from dataset.dataset_helper import load_paired_data, read_gene
from utils.weight_init import weight_init
from utils.helper import (
    EarlyStopping,
    compute_pos_weight_from_loader,
    get_zscore_stats,
    get_transformer_params,
    is_no_decay,
    to_jsonable,
    _as_dense_list,
    _safe_concat,
)


def make_con_name(config: Dict[str, Any], sort_keys: bool = True) -> str:
    items = sorted(config.items()) if sort_keys else config.items()
    return "_".join(f"{k}_{v}" for k, v in items)


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def build_device(cuda_loc: int) -> torch.device:
    if torch.cuda.is_available():
        torch.cuda.set_device(cuda_loc)
        return torch.device(f"cuda:{cuda_loc}")
    return torch.device("cpu")


def _sanitize_batch_inplace(data) -> None:
    if hasattr(data, "x") and isinstance(data.x, torch.Tensor):
        data.x = torch.nan_to_num(data.x, nan=0.0, posinf=1e4, neginf=-1e4)
    if hasattr(data, "gene_features") and isinstance(data.gene_features, torch.Tensor):
        data.gene_features = torch.nan_to_num(data.gene_features, nan=0.0, posinf=1e4, neginf=-1e4)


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


def ramp_prob(epoch: int, ramp_start: int, ramp_end: int, p_final: float) -> float:
    """Linear ramp from 0 -> p_final over [ramp_start, ramp_end]."""
    if ramp_end <= ramp_start:
        return float(p_final)
    if epoch <= ramp_start:
        return 0.0
    if epoch >= ramp_end:
        return float(p_final)
    t = (epoch - ramp_start) / (ramp_end - ramp_start)
    return float(p_final) * float(t)


def build_optimizer_and_scheduler(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    epochs: int,
) -> Tuple[torch.optim.Optimizer, Optional[torch.optim.lr_scheduler._LRScheduler], int]:

    gene_emb_params, wsi_emb_params = [], []
    tr_decay, tr_no_decay, other_no_decay, head_params = [], [], [], []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "transformer" in n:
            (tr_no_decay if is_no_decay(n) else tr_decay).append(p)
        elif is_no_decay(n):
            other_no_decay.append(p)
        elif "modules_cls" in n:
            head_params.append(p)
        elif "modules_emb_src.gene" in n:
            gene_emb_params.append(p)
        else:
            wsi_emb_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": gene_emb_params, "lr": base_lr,     "weight_decay": weight_decay * 0.1},
            {"params": wsi_emb_params,  "lr": base_lr * 5, "weight_decay": weight_decay},
            {"params": head_params,     "lr": base_lr,     "weight_decay": weight_decay},
            {"params": tr_decay,        "lr": base_lr * 0.1, "weight_decay": weight_decay * 0.5},
            {"params": tr_no_decay,     "lr": base_lr,     "weight_decay": 0.0},
            {"params": other_no_decay,  "lr": base_lr,     "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
    )

    gene_warm_epochs = 5
    other_warm_epochs = 5

    def warm_linear(ep: int, warm_e: int) -> float:
        return min(1.0, (ep + 1) / max(1, warm_e))

    lambda_warm = LambdaLR(
        optimizer,
        lr_lambda=[
            lambda e: warm_linear(e, gene_warm_epochs),   # gene
            lambda e: warm_linear(e, other_warm_epochs),  # wsi
            lambda e: warm_linear(e, other_warm_epochs),  # head
            lambda e: warm_linear(e, other_warm_epochs),  # tr_decay
            lambda e: warm_linear(e, other_warm_epochs),  # tr_no_decay
            lambda e: warm_linear(e, other_warm_epochs),  # other_no_decay
        ],
    )
    cosine = CosineAnnealingLR(optimizer, T_max=epochs)
    scheduler = SequentialLR(optimizer, schedulers=[lambda_warm, cosine], milestones=[other_warm_epochs])

    patience = 8
    return optimizer, scheduler, patience


def _grads_all_finite(model: nn.Module) -> bool:
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return False
    return True


def train_one_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader,
    acm_steps: int,
    log_every: int = 100,
    p_ge: float = 0.0,
    p_wsi: float = 0.0,
) -> None:

    model.train()
    optimizer.zero_grad(set_to_none=True)

    transformer_params = get_transformer_params(model)
    transformer_param_ids = {id(p) for p in transformer_params}
    other_params = [p for p in model.parameters() if id(p) not in transformer_param_ids]

    do_stochastic_masking = (p_ge > 0.0) or (p_wsi > 0.0)

    for i, data in enumerate(train_loader):
        _sanitize_batch_inplace(data)

        cur_mask_gene = False
        cur_mask_wsi = False

        if do_stochastic_masking:
            m_ge = (np.random.rand() < p_ge)
            m_wsi = (np.random.rand() < p_wsi)
            # if both sampled, keep one modality (random tie-break)
            if m_ge and m_wsi:
                if np.random.rand() < 0.5:
                    m_ge = False
                else:
                    m_wsi = False
            cur_mask_gene = bool(m_ge)
            cur_mask_wsi = bool(m_wsi)

        x, mask, skip_embedding = build_inputs(data, cur_mask_gene, cur_mask_wsi)
        pred, label, loss = model(x, mask, skip_embedding, return_out_emb=False)

        if not torch.isfinite(loss):
            print(f"[train dbg] step {i}: non-finite loss; skipping")
            optimizer.zero_grad(set_to_none=True)
            continue

        # gradient accumulation scaling
        micro = (i + 1) % acm_steps or acm_steps
        (loss / micro).backward()

        # clip (pre-step)
        if transformer_params:
            nn.utils.clip_grad_norm_(transformer_params, 3.0)
        if other_params:
            nn.utils.clip_grad_norm_(other_params, 1.0)

        step_boundary = ((i + 1) % acm_steps == 0) or (i + 1 == len(train_loader))
        if step_boundary:
            if _grads_all_finite(model):
                optimizer.step()
            else:
                print("[warn] non-finite grads — skipping optimizer.step()")
            optimizer.zero_grad(set_to_none=True)

        if (i % log_every) == 0:
            with torch.no_grad():
                logits = pred["is_positive"].detach()
                if torch.isfinite(logits).all():
                    mu, sd = float(logits.mean().item()), float(logits.std().item())
                    if do_stochastic_masking:
                        print(
                            f"[train dbg] step {i}: loss={loss.item():.3f}, "
                            f"|logit| μ/σ={mu:.2f}/{sd:.2f}, "
                            f"mask(gene,WSI)=({int(mask['gene'])},{int(mask['WSI'])})"
                        )
                    else:
                        print(f"[train dbg] step {i}: loss={loss.item():.3f}, |logit| μ/σ={mu:.2f}/{sd:.2f}")
                else:
                    print(f"[train dbg] step {i}: logits non-finite")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    mode: str = "both",
) -> Tuple[float, float, float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    mode ∈ {"both","wsi","gene"}
      - wsi:  gene masked
      - gene: wsi masked
      - both: both present
    """
    if mode not in ("both", "wsi", "gene"):
        raise ValueError(f"Unknown mode: {mode}")

    model.eval()

    loss_list: List[float] = []
    acc_list: List[float] = []
    pred_list: List[torch.Tensor] = []
    label_list: List[torch.Tensor] = []
    emb_list: List[torch.Tensor] = []

    for data in loader:
        _sanitize_batch_inplace(data)

        x = {"gene": data, "WSI": data}
        if mode == "wsi":
            mask = {"gene": True, "WSI": False}
        elif mode == "gene":
            mask = {"gene": False, "WSI": True}
        else:
            mask = {"gene": False, "WSI": False}
        skip_embedding = {"gene": False, "WSI": False}

        emb, pred, label, loss = model(x, mask, skip_embedding, return_out_emb=True)

        dense_embs = _as_dense_list(emb)
        if not dense_embs:
            raise ValueError("Model returned empty embeddings (emb).")
        emb_cat = _safe_concat(dense_embs)
        emb_list.append(emb_cat.detach().cpu())

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite eval loss.")
        logits = pred["is_positive"].detach().cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits in eval.")

        probs = torch.sigmoid(logits)
        pred_list.append(probs)
        label_list.append(label.detach().cpu())
        loss_list.append(float(loss.detach().cpu().item()))

        acc = ((probs >= 0.5).float() == label.detach().cpu().float()).float().mean()
        acc_list.append(float(acc.item()))

    avg_loss = float(np.mean(loss_list)) if loss_list else float("nan")
    avg_acc = float(np.mean(acc_list)) if acc_list else float("nan")

    preds = torch.cat(pred_list).numpy() if pred_list else np.array([])
    labs = torch.cat(label_list).numpy() if label_list else np.array([])
    try:
        auroc = float(roc_auc_score(labs, preds))
    except Exception:
        auroc = float("nan")

    return (
        avg_loss,
        avg_acc,
        auroc,
        torch.cat(emb_list) if emb_list else torch.empty(0),
        torch.cat(pred_list) if pred_list else torch.empty(0),
        torch.cat(label_list) if label_list else torch.empty(0),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Train the flexible fusion model.)")

    # device
    p.add_argument("--cuda-loc", type=int, default=0)

    # data
    p.add_argument("--root", type=str, required=True, help="paired/fusion data root")
    p.add_argument("--gene-dir", type=str, required=True)
    p.add_argument("--img-dir", type=str, required=True)
    p.add_argument("--n-fold", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--acm-steps", type=int, default=2)

    # feature model
    p.add_argument("--feat-model", type=str, default="uni")
    p.add_argument("--dim", type=int, default=None, help="Override feature dim; otherwise inferred from feat-model")

    # model
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--nenc", type=int, default=1)
    p.add_argument("--n-cluster", type=int, default=20)
    p.add_argument("--use-token-norm", action="store_true")

    # training
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--log-every", type=int, default=100)

    # stochastic masking (optional regularization)
    p.add_argument("--p-ge", type=float, default=None, help="Final stochastic masking prob for gene (default -> --mdrop)")
    p.add_argument("--p-wsi", type=float, default=None, help="Final stochastic masking prob for WSI (default -> --mdrop)")
    p.add_argument("--mdrop", type=float, default=0.3, help="Default final stochastic masking prob if p-ge/p-wsi not set")
    p.add_argument("--ramp-end", type=int, default=5, help="Epoch (inclusive) to finish ramping p to final value")

    # output
    p.add_argument("--ckpt-root", type=str, default="../ckpt", help="Checkpoint root directory")
    p.add_argument("--model-name", type=str, default="Flexible_fusion", help="Subdir name under ckpt-root")
    p.add_argument("--run-name", type=str, default=None, help="Override con_name; if omitted, build from config")
    p.add_argument("--sort-config-keys", action="store_true", help="Make con_name deterministic by sorting keys")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = build_device(args.cuda_loc)

    feat_dim = {"uni": 1024, "ctrans": 768, "simclr": 512}
    if args.feat_model not in feat_dim and args.dim is None:
        raise ValueError(f"Unknown feat-model '{args.feat_model}'. Provide --dim to override.")
    dim = args.dim if args.dim is not None else feat_dim[args.feat_model]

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

    out_dir = os.path.join(args.ckpt_root, args.model_name, con_name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[run] model_name={args.model_name}")
    print(f"[run] con_name={con_name}")
    print(f"[run] out_dir={out_dir}")
    print(f"[run] device={device}")

    # data loaders
    train_loader, valid_loader = load_paired_data(
        args.root, args.gene_dir, args.img_dir, args.n_fold, dim, args.batch_size
    )
    gene_train_loader, _ = read_gene(args.gene_dir, batch_size=args.batch_size)
    train_means, train_stds = get_zscore_stats(gene_train_loader)

    all_folds: List[Dict[str, Any]] = []

    for fold in range(args.n_fold):
        print(f"\n===== Fold {fold} =====")
        torch.cuda.empty_cache()

        # pos_weight from training loader
        pos_weight, pos_cnt, neg_cnt = compute_pos_weight_from_loader(train_loader[fold], device)
        print(f"[fold {fold}] train counts: pos={pos_cnt}, neg={neg_cnt}, pos_weight={pos_weight.item():.3f}")
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")

        model = Transformer(
            src_modalities={
                "gene": {"type": "numerical", "shape": [200]},
                "WSI":  {"type": "imaging",  "shape": [dim]},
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

        # init
        head = model.modules_cls["is_positive"]
        head.apply(weight_init)
        if hasattr(model, "emb_aux"):
            nn.init.normal_(model.emb_aux, mean=0.0, std=0.01)

        prior = pos_cnt / max(pos_cnt + neg_cnt, 1)
        bias_init = np.log(prior / max(1 - prior, 1e-6))
        with torch.no_grad():
            head[-1].bias.fill_(bias_init)

        # optimizer/scheduler
        optimizer, scheduler, patience = build_optimizer_and_scheduler(
            model=model,
            base_lr=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
        )

        # early stopping
        early_stopper = EarlyStopping(
            monitor="val_auroc",
            mode="max",
            patience=patience,
            min_delta=3e-3,
            min_epochs=10,
            restore_best=True,
        )

        history = {"train_loss": [], "train_auroc": [], "val_loss": [], "val_auroc": [], "lr": []}
        best = {
            "epoch": None,
            "val_auroc": -float("inf"),
            "val_loss": float("inf"),
            "ckpt_path": os.path.join(out_dir, f"fold_{fold}_best.pt"),
        }

        for e in range(args.epochs):
            # ramp p from 0 -> final over first args.ramp_end epochs
            p_ge_final = args.p_ge if args.p_ge is not None else args.mdrop
            p_wsi_final = args.p_wsi if args.p_wsi is not None else args.mdrop
            p_ge = ramp_prob(e, ramp_start=0, ramp_end=args.ramp_end, p_final=p_ge_final)
            p_wsi = ramp_prob(e, ramp_start=0, ramp_end=args.ramp_end, p_final=p_wsi_final)

            train_one_epoch(
                model=model,
                optimizer=optimizer,
                train_loader=train_loader[fold],
                acm_steps=args.acm_steps,
                log_every=args.log_every,
                p_ge=p_ge,
                p_wsi=p_wsi,
            )

            # fusion training always evaluates with mode="both"
            train_loss, _, train_auroc, *_ = evaluate(model, train_loader[fold], mode="both")
            val_loss, _, val_auroc, *_ = evaluate(model, valid_loader[fold], mode="both")

            if scheduler is not None:
                scheduler.step()

            current_lr = float(optimizer.param_groups[0]["lr"])  # fine to log the first group

            history["train_loss"].append(None if np.isnan(train_loss) else float(train_loss))
            history["train_auroc"].append(None if np.isnan(train_auroc) else float(train_auroc))
            history["val_loss"].append(None if np.isnan(val_loss) else float(val_loss))
            history["val_auroc"].append(None if np.isnan(val_auroc) else float(val_auroc))
            history["lr"].append(current_lr)

            print(
                f"Epoch: {e:02d} | lr: {current_lr:.2e} | "
                f"train loss: {train_loss:.4f} AUROC: {train_auroc:.3f} | "
                f"val loss: {val_loss:.4f} AUROC: {val_auroc:.3f}"
            )

            # best checkpoint by val_auroc
            if (val_auroc is not None) and (not np.isnan(val_auroc)) and (val_auroc > best["val_auroc"] + 1e-12):
                best["val_auroc"] = float(val_auroc)
                best["val_loss"] = float(val_loss)
                best["epoch"] = int(e)
                torch.save(model.state_dict(), best["ckpt_path"])

            # early stop
            should_stop = False
            if val_auroc is not None and not np.isnan(val_auroc):
                should_stop = early_stopper.step(float(val_auroc), model, e)

            if should_stop:
                print(
                    f"[EarlyStopping] stop @ {e}, best AUROC {early_stopper.best_score:.4f} "
                    f"@ epoch {early_stopper.best_epoch}"
                )
                # model restored inside EarlyStopping (restore_best=True)
                torch.save(model.state_dict(), best["ckpt_path"])
                break

            gc.collect()
            torch.cuda.empty_cache()

        # load best and export fold artifacts
        model.load_state_dict(torch.load(best["ckpt_path"], map_location=device))
        train_loss_b, _, train_auroc_b, _, train_pred_b, train_label_b = evaluate(
            model, train_loader[fold], mode="both"
        )
        val_loss_b, _, val_auroc_b, _, val_pred_b, val_label_b = evaluate(
            model, valid_loader[fold], mode="both"
        )

        fold_log = {
            "fold": fold,
            "history": history,
            "best": {
                "epoch": best["epoch"],
                "val_auroc": float(val_auroc_b) if not np.isnan(val_auroc_b) else None,
                "val_loss": float(val_loss_b) if not np.isnan(val_loss_b) else None,
                "ckpt_path": best["ckpt_path"],
            },
            "artifacts": {
                "train_pred": train_pred_b.cpu().numpy(),
                "train_label": train_label_b.cpu().numpy(),
                "val_pred": val_pred_b.cpu().numpy(),
                "val_label": val_label_b.cpu().numpy(),
            },
        }
        all_folds.append(fold_log)

        del model
        torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "training_logs.json"), "w") as f:
        json.dump(to_jsonable(all_folds), f, indent=2)

    print(f"\n[done] wrote logs to: {os.path.join(out_dir, 'training_logs.json')}")


if __name__ == "__main__":
    main()