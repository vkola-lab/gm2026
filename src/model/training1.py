'''
    File name: training1.py
    Date created: Nov/2025
    Objective:
    Train the single- or dual- modality model (a/b/c/d).
'''

import os
import sys
import json
import gc
import argparse
from typing import Any, Dict, Tuple, List, Literal, Optional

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
        return "WSI_only"       # gene masked, wsi on
    if (not mask_gene) and mask_wsi:
        return "GE_only"        # wsi masked, gene on
    return "WSI_GE"             # both on


def build_optimizer_and_scheduler(
    scenario: str,
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    epochs: int,
) -> Tuple[
    torch.optim.Optimizer,
    Optional[torch.optim.lr_scheduler._LRScheduler],
    int]:
    """
    Returns (optimizer, scheduler, patience).
    """
    if scenario in ("WSI_only", "GE_only"):
        
        tr_decay, tr_no_decay, head_params, gcn_params = [], [], [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "transformer" in n:
                (tr_no_decay if is_no_decay(n) else tr_decay).append(p)
            elif "modules_cls" in n or "head" in n:
                head_params.append(p)
            else:
                gcn_params.append(p)

        if scenario == "WSI_only":
            tr_decay_lr_mult = 0.05
            warm_epochs = 8
            patience = 10
        else:  # GE_only
            tr_decay_lr_mult = 0.03
            warm_epochs = 3
            patience = 8

        optimizer = torch.optim.AdamW(
            [
                {"params": head_params, "lr": base_lr, "weight_decay": weight_decay},
                {"params": gcn_params,  "lr": base_lr, "weight_decay": weight_decay},
                {"params": tr_decay,    "lr": base_lr * tr_decay_lr_mult, "weight_decay": weight_decay * 0.5},
                {"params": tr_no_decay, "lr": base_lr * 0.2, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.999),
        )

        def warm_lambda(ep): 
            return min(1.0, (ep + 1) / warm_epochs)

        lambda_warm = LambdaLR(
            optimizer,
            lr_lambda=[lambda _: 1.0, lambda _: 1.0, warm_lambda, warm_lambda],
        )
        cosine = CosineAnnealingLR(optimizer, T_max=epochs)
        scheduler = SequentialLR(optimizer, schedulers=[lambda_warm, cosine], milestones=[warm_epochs])

        return optimizer, scheduler, patience

    elif scenario == "WSI_GE":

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
                {"params": gene_emb_params, "lr": base_lr,    "weight_decay": weight_decay * 0.1},
                {"params": wsi_emb_params,  "lr": base_lr*5,  "weight_decay": weight_decay},
                {"params": head_params,     "lr": base_lr,    "weight_decay": weight_decay},
                {"params": tr_decay,        "lr": base_lr*0.1,"weight_decay": weight_decay * 0.5},
                {"params": tr_no_decay,     "lr": base_lr,    "weight_decay": 0.0},
                {"params": other_no_decay,  "lr": base_lr,    "weight_decay": 0.0},
            ],
            betas=(0.9, 0.999),
        )

        gene_warm_epochs = 5
        other_warm_epochs = 5

        def warm_linear(ep, warm_e): 
            return min(1.0, (ep + 1) / max(1, warm_e))

        lambda_warm = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=[
                lambda e: warm_linear(e, gene_warm_epochs),   # gene branch
                lambda e: warm_linear(e, other_warm_epochs),  # wsi branch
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

    else:
        raise ValueError(f"Unknown scenario: {scenario}")


def ramp_prob(epoch: int, ramp_start: int, ramp_end: int, p_final: float) -> float:
    """Linear ramp from 0 to p_final over [ramp_start, ramp_end]."""
    if ramp_end <= ramp_start:
        return float(p_final)
    if epoch <= ramp_start:
        return 0.0
    if epoch >= ramp_end:
        return float(p_final)
    t = (epoch - ramp_start) / (ramp_end - ramp_start)
    return float(p_final) * float(t)



def train_one_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader,
    acm_steps: int,
    mask_gene: bool,
    mask_wsi: bool,
    log_every: int = 100,
    # --- only used when WSI_GE, i.e., both masks are False ---
    p_ge: float = 0.0,
    p_wsi: float = 0.0,
) -> None:
    """
    For WSI_only / GE_only:
      - uses the fixed masks from (mask_gene, mask_wsi)

    For WSI_GE (both masks False):
      - randomly masks gene with prob p_ge and WSI with prob p_wsi per batch
      - if both sampled to be masked, keeps one modality (random tie-break)
    """

    model.train()
    optimizer.zero_grad(set_to_none=True)

    transformer_params = get_transformer_params(model)
    transformer_param_ids = {id(p) for p in transformer_params}
    other_params = [p for p in model.parameters() if id(p) not in transformer_param_ids]

    do_stochastic_masking = (not mask_gene) and (not mask_wsi) and (p_ge > 0.0 or p_wsi > 0.0)

    for i, data in enumerate(train_loader):

        cur_mask_gene = mask_gene
        cur_mask_wsi = mask_wsi

        if do_stochastic_masking:
            # sample per-batch random masking
            m_ge = (np.random.rand() < p_ge)
            m_wsi = (np.random.rand() < p_wsi)

            # if both sampled, keep one modality (prefer to keep gene half the time)
            if m_ge and m_wsi:
                if np.random.rand() < 0.5:
                    m_ge = False
                else:
                    m_wsi = False

            cur_mask_gene = bool(m_ge)
            cur_mask_wsi  = bool(m_wsi)
        
        x, mask, skip_embedding = build_inputs(data, cur_mask_gene, cur_mask_wsi)
        pred, label, loss = model(x, mask, skip_embedding, return_out_emb=False)

        (loss / acm_steps).backward()

        if (i % log_every) == 0:
            with torch.no_grad():
                logits = pred["is_positive"].detach()
                logit_mean = float(logits.mean().item())
                logit_std = float(logits.std().item())
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5

                
                if do_stochastic_masking:
                    print(
                        f"[train dbg] step {i}: loss={loss.item():.3f}, "
                        f"|logit| μ/σ={logit_mean:.2f}/{logit_std:.2f}, grad_norm≈{total_norm:.2f}, "
                        f"mask(gene,WSI)=({int(mask['gene'])},{int(mask['WSI'])})"
                    )
                else:
                    print(
                        f"[train dbg] step {i}: loss={loss.item():.3f}, "
                        f"|logit| μ/σ={logit_mean:.2f}/{logit_std:.2f}, grad_norm≈{total_norm:.2f}"
                    )

        step_boundary = ((i + 1) % acm_steps == 0) or (i + 1 == len(train_loader))
        if step_boundary:
            if transformer_params:
                nn.utils.clip_grad_norm_(transformer_params, max_norm=3.0)
            if other_params:
                nn.utils.clip_grad_norm_(other_params, max_norm=1.0)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)



# evaluation mode
Mode = Literal["default", "both", "wsi", "gene"]

def _mask_from_mode(mode: Mode, mask_gene: bool, mask_wsi: bool) -> Dict[str, bool]:
    """
    - default: use CLI masks (mask_gene/mask_wsi)
    - wsi:     evaluate with WSI only (gene masked)
    - gene:    evaluate with gene only (WSI masked)
    - both:    evaluate with both present
    """
    if mode == "default":
        return {"gene": bool(mask_gene), "WSI": bool(mask_wsi)}
    if mode == "wsi":
        return {"gene": True, "WSI": False}
    if mode == "gene":
        return {"gene": False, "WSI": True}
    if mode == "both":
        return {"gene": False, "WSI": False}
    raise ValueError(f"Unknown mode: {mode}")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    mask_gene: bool,
    mask_wsi: bool,
    mode: Mode = "default",
) -> Tuple[float, float, float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    For non-WSI_GE scenarios, call with mode="default" (uses CLI masks).
    For WSI_GE scenario, you can call with mode in {"both","wsi","gene"}.
    """
    model.eval()

    loss_list: List[float] = []
    acc_list: List[float] = []
    pred_list: List[torch.Tensor] = []
    label_list: List[torch.Tensor] = []
    emb_list: List[torch.Tensor] = []

    mask_eval = _mask_from_mode(mode, mask_gene, mask_wsi)

    for data in loader:
        
        x, _, skip_embedding = build_inputs(data, mask_gene=mask_eval["gene"], mask_wsi=mask_eval["WSI"])
        emb, pred, label, loss = model(x, mask_eval, skip_embedding, return_out_emb=True)

        dense_embs = _as_dense_list(emb)
        if not dense_embs:
            raise ValueError("Model returned empty embeddings (emb).")
        emb_cat = _safe_concat(dense_embs)
        emb_list.append(emb_cat.detach().cpu())

        logits = pred["is_positive"].detach().cpu()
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

    p = argparse.ArgumentParser("Train the single- or dual- modality model (a/b/c/d).")

    # device
    p.add_argument("--cuda-loc", type=int, default=0)

    # data
    p.add_argument("--root", type=str, required=True, help="paired data root")
    p.add_argument("--gene-dir", type=str, required=True)
    p.add_argument("--img-dir", type=str, required=True)
    p.add_argument("--n-fold", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--acm-steps", type=int, default=2)

    # modalities / masks
    p.add_argument("--mask-gene", action="store_true")
    p.add_argument("--mask-wsi", action="store_true")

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
    
    # stochastic masking (WSI_GE only)
    p.add_argument(
        "--p-ge",
        type=float,
        default=None,
        help="Final stochastic masking probability for gene branch (WSI_GE only). "
            "If None, defaults to --mdrop.",
    )
    p.add_argument(
        "--p-wsi",
        type=float,
        default=None,
        help="Final stochastic masking probability for WSI branch (WSI_GE only). "
            "If None, defaults to --mdrop.",
    )
    p.add_argument(
        "--mdrop",
        type=float,
        default=0.3,
        help="Default final stochastic masking probability (used when --p-ge / --p-wsi are not set).",
    )

    # Output
    p.add_argument("--ckpt-root", type=str, default="../ckpt", help="Checkpoint root directory")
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

    if args.mask_gene:
        if not args.mask_wsi:
            model_name = "WSI"
        else:
            raise ValueError("mask_gene=True and mask_wsi=True is not supported in this script.")
    elif args.mask_wsi:
        model_name = "GE"
    else:
        model_name = "WSI_GE"

    scenario = scenario_key(args.mask_gene, args.mask_wsi)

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

    out_dir = os.path.join(args.ckpt_root, model_name, con_name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[run] scenario={scenario}")
    print(f"[run] model_name={model_name}")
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
        os.makedirs(out_dir, exist_ok=True)

        torch.cuda.empty_cache()

        # pos_weight computed on training loader
        pos_weight, pos_cnt, neg_cnt = compute_pos_weight_from_loader(train_loader[fold], device)
        print(f"[fold {fold}] train counts: pos={pos_cnt}, neg={neg_cnt}, pos_weight={pos_weight.item():.3f}")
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

        # weight init
        head = model.modules_cls["is_positive"]
        head.apply(weight_init)
        if hasattr(model, "emb_aux"):
            nn.init.normal_(model.emb_aux, mean=0.0, std=0.01)

        # bias init based on class prior
        prior = pos_cnt / max(pos_cnt + neg_cnt, 1)
        bias_init = np.log(prior / max(1 - prior, 1e-6))
        with torch.no_grad():
            head = model.modules_cls["is_positive"]
            head[-1].bias.fill_(bias_init)

        # optimizer and scheduler
        optimizer, scheduler, patience = build_optimizer_and_scheduler(
            scenario=scenario,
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

        # history
        if scenario != "WSI_GE":
            history = {"train_loss": [], "val_loss": [], "train_auroc": [], "val_auroc": [], "lr": []}
        else:
            history = {
                "train_loss": [], "train_auroc": [],
                "val_loss_wsi": [], "val_loss_gene": [],
                "val_auroc_wsi": [], "val_auroc_gene": [],
                "val_score_min": [],
                "lr": [],
            }
        best = {
            "epoch": None,
            "val_auroc": -float("inf"),  # for WSI_GE: stores min-AUROC
            "val_loss": float("inf"),
            "ckpt_path": os.path.join(out_dir, f"fold_{fold}_best.pt"),
        }

        # training loop
        for e in range(args.epochs):
            if scenario == "WSI_GE":
                # ramp stochastic masking prob from 0 -> args.mdrop over first few epochs
                p_ge  = ramp_prob(e, ramp_start=0, ramp_end=5, p_final=(args.p_ge  if args.p_ge  is not None else args.mdrop))
                p_wsi = ramp_prob(e, ramp_start=0, ramp_end=5, p_final=(args.p_wsi if args.p_wsi is not None else args.mdrop))
                
                train_one_epoch(
                    model=model,
                    optimizer=optimizer,
                    train_loader=train_loader[fold],
                    acm_steps=args.acm_steps,
                    mask_gene=args.mask_gene,   # should be False in WSI_GE
                    mask_wsi=args.mask_wsi,     # should be False in WSI_GE
                    log_every=args.log_every,
                    p_ge=p_ge,
                    p_wsi=p_wsi,
                )
            else:
                train_one_epoch(
                    model=model,
                    optimizer=optimizer,
                    train_loader=train_loader[fold],
                    acm_steps=args.acm_steps,
                    mask_gene=args.mask_gene,
                    mask_wsi=args.mask_wsi,
                    log_every=args.log_every,
                )

            # train metrics under default/CLI masks
            train_loss, _, train_auroc, *_ = evaluate(
                model, train_loader[fold], args.mask_gene, args.mask_wsi, mode="default"
            )
            # val metrics (scenario-aware)
            if scenario != "WSI_GE":
                val_loss, _, val_auroc, *_ = evaluate(
                    model, valid_loader[fold], args.mask_gene, args.mask_wsi, mode="default"
                )
                val_score = val_auroc
            else:
                # WSI-only view (gene masked)
                val_loss_wsi, _, val_auroc_wsi, *_ = evaluate(
                    model, valid_loader[fold], mask_gene=False, mask_wsi=False, mode="wsi"
                )
                # gene-only view (WSI masked)
                val_loss_gene, _, val_auroc_gene, *_ = evaluate(
                    model, valid_loader[fold], mask_gene=False, mask_wsi=False, mode="gene"
                )
                val_score = float(np.nanmin([val_auroc_wsi, val_auroc_gene]))

            if scheduler is not None:
                scheduler.step()

            current_lr = float(optimizer.param_groups[-1]["lr"])

             # record history
            history["train_loss"].append(float(train_loss))
            history["train_auroc"].append(None if np.isnan(train_auroc) else float(train_auroc))
            history["lr"].append(current_lr)

            if scenario != "WSI_GE":
                history["val_loss"].append(float(val_loss))
                history["val_auroc"].append(None if np.isnan(val_auroc) else float(val_auroc))

                print(
                    f"Epoch: {e:02d} | lr: {current_lr:.2e} | "
                    f"train loss: {train_loss:.4f} | val loss: {val_loss:.4f} | "
                    f"train AUROC: {train_auroc:.3f} | val AUROC: {val_auroc:.3f}"
                )
            else:
                history["val_loss_wsi"].append(float(val_loss_wsi))
                history["val_loss_gene"].append(float(val_loss_gene))
                history["val_auroc_wsi"].append(None if np.isnan(val_auroc_wsi) else float(val_auroc_wsi))
                history["val_auroc_gene"].append(None if np.isnan(val_auroc_gene) else float(val_auroc_gene))
                history["val_score_min"].append(None if np.isnan(val_score) else float(val_score))

                print(
                    f"Epoch: {e:02d} | lr: {current_lr:.2e} | "
                    f"train loss: {train_loss:.4f} AUROC: {train_auroc:.3f} | "
                    f"val (WSI) loss: {val_loss_wsi:.4f} AUROC: {val_auroc_wsi:.3f} | "
                    f"val (GE) loss: {val_loss_gene:.4f} AUROC: {val_auroc_gene:.3f} | "
                    f"val score[min]: {val_score:.3f}"
                )

            
            # best checkpointing by val_score
            if (val_score is not None) and (not np.isnan(val_score)) and (val_score > best["val_auroc"] + 1e-12):
                best["val_auroc"] = float(val_score)
                best["val_loss"] = float(val_loss) if scenario != "WSI_GE" else float(0.5 * (val_loss_wsi + val_loss_gene))
                best["epoch"] = int(e)
                torch.save(model.state_dict(), best["ckpt_path"])

            # early stop
            should_stop = False
            if val_score is not None and not np.isnan(val_score):
                should_stop = early_stopper.step(float(val_score), model, e)

            if should_stop:
                print(
                    f"[EarlyStopping] stop @ {e}, best score {early_stopper.best_score:.4f} "
                    f"@ epoch {early_stopper.best_epoch}"
                )
                # model has been restored to best_state inside EarlyStopping (restore_best=True)
                torch.save(model.state_dict(), best["ckpt_path"])
                break

            gc.collect()
            torch.cuda.empty_cache()

        # load best and export fold artifacts (train + val)
        model.load_state_dict(torch.load(best["ckpt_path"], map_location=device))
        if scenario != "WSI_GE":
            train_loss_b, _, train_auroc_b, _, train_pred_b, train_label_b = evaluate(
                model, train_loader[fold], args.mask_gene, args.mask_wsi, mode="default"
            )
            val_loss_b, _, val_auroc_b, _, val_pred_b, val_label_b = evaluate(
                model, valid_loader[fold], args.mask_gene, args.mask_wsi, mode="default"
            )
            fold_log = {
                "fold": fold,
                "history": history,
                "best": {
                    "epoch": best["epoch"],
                    "val_auroc": float(val_auroc_b) if not np.isnan(val_auroc_b) else None,
                    "val_loss": float(val_loss_b),
                    "ckpt_path": best["ckpt_path"],
                },
                "artifacts": {
                    "train_pred": train_pred_b.cpu().numpy(),
                    "train_label": train_label_b.cpu().numpy(),
                    "val_pred": val_pred_b.cpu().numpy(),
                    "val_label": val_label_b.cpu().numpy(),
                },
            }
        else:
            # for WSI_GE: export train(both), val(wsi), val(gene)
            train_loss_b, _, train_auroc_b, _, train_pred_b, train_label_b = evaluate(
                model, train_loader[fold], mask_gene=False, mask_wsi=False, mode="both"
            )
            val_wsi = evaluate(model, valid_loader[fold], mask_gene=False, mask_wsi=False, mode="wsi")
            val_gene = evaluate(model, valid_loader[fold], mask_gene=False, mask_wsi=False, mode="gene")
            val_min_auroc = float(np.nanmin([val_wsi[2], val_gene[2]]))

            fold_log = {
                "fold": fold,
                "history": history,
                "best": {
                    "epoch": best["epoch"],
                    "val_min_auroc": val_min_auroc if not np.isnan(val_min_auroc) else None,
                    "val_wsi_auroc": float(val_wsi[2]) if not np.isnan(val_wsi[2]) else None,
                    "val_gene_auroc": float(val_gene[2]) if not np.isnan(val_gene[2]) else None,
                    "ckpt_path": best["ckpt_path"],
                },
                "artifacts": {
                    "train_pred": train_pred_b.cpu().numpy(),
                    "train_label": train_label_b.cpu().numpy(),
                    "val_pred_wsi": val_wsi[4].cpu().numpy(),
                    "val_label_wsi": val_wsi[5].cpu().numpy(),
                    "val_pred_gene": val_gene[4].cpu().numpy(),
                    "val_label_gene": val_gene[5].cpu().numpy(),
                },
            }

        all_folds.append(fold_log)

        del model
        torch.cuda.empty_cache()

    json_safe = to_jsonable(all_folds)
    with open(os.path.join(out_dir, "training_logs.json"), "w") as f:
        json.dump(json_safe, f, indent=2)

    print(f"\n[done] wrote logs to: {os.path.join(out_dir, 'training_logs.json')}")


if __name__ == "__main__":
    main()