'''
    File name: extract_features.py
    Date created: Nov/2025
    Objective:
    - Extract and save UNI patch features (features.pt)
    - Save coordinates (c_idx.txt) and sparse edges (adj_s.pt)
    Output structure:
        <output>/<dataset>/<WSI_NAME>/
            features.pt
            c_idx.txt
            adj_s.pt
'''

import os
import re
import glob
import json
import math
import argparse
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

import timm
from timm.data import resolve_data_config, create_transform
from PIL import Image


# -----------------------
# Cache dirs
# -----------------------
os.environ.setdefault("HF_HOME", "cache/huggingface")
os.environ.setdefault("HF_HUB_CACHE", "cache/huggingface/hub")
os.environ.setdefault("TRANSFORMERS_CACHE", "cache/huggingface/transformers")
os.environ.setdefault("HF_DATASETS_CACHE", "cache/huggingface/datasets")
os.environ.setdefault("HF_MODULES_CACHE", "cache/huggingface/modules")


# -----------------------
# Helpers
# -----------------------
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".jfif"}


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def list_patches_dir(wsi_dir: str) -> list[str]:
    p = Path(wsi_dir)
    paths = []
    for ext in IMG_EXTS:
        paths.extend(p.glob(f"*{ext}"))
    return sorted([str(x) for x in paths])


def parse_xy_from_patch_path(p: str) -> tuple[int, int]:
    """
    Expects filename stem like 'x_y'.
    Robustly extracts the last two integers in the stem.
    """
    stem = Path(p).stem                 # e.g. "123_456"
    nums = re.findall(r"-?\d+", stem)
    if len(nums) < 2:
        raise ValueError(f"Cannot parse (x,y) from patch filename: {p}")
    return int(nums[-2]), int(nums[-1])


def save_c_idx_txt(out_path: Path, patch_paths: list[str]) -> list[tuple[int, int]]:
    coords = [parse_xy_from_patch_path(p) for p in patch_paths]
    with open(out_path, "w") as f:
        for x, y in coords:
            f.write(f"{x}\t{y}\n")
    return coords


def build_edge_index_from_coords(coords: list[tuple[int, int]], tol: int = 1) -> torch.Tensor:
    """
    Build undirected 8-neighborhood edges (|dx|<=tol, |dy|<=tol, not both 0),
    Returns:
        edge_index: LongTensor of shape [2, E] where each column is an undirected edge (i, j) with i<j.
    """
    idx = {xy: i for i, xy in enumerate(coords)}
    src, dst = [], []

    for i, (x, y) in enumerate(coords):
        for dx in range(-tol, tol + 1):
            for dy in range(-tol, tol + 1):
                if dx == 0 and dy == 0:
                    continue
                j = idx.get((x + dx, y + dy))
                if j is not None and i < j:
                    # store undirected edge once (upper-triangular)
                    src.append(i)
                    dst.append(j)

    return torch.tensor([src, dst], dtype=torch.int64)


class PatchDatasetPIL(Dataset):
    def __init__(self, patch_paths: list[str], transform):
        self.paths = patch_paths
        self.tf = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img)  # Tensor [3,H,W]


@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    dl: DataLoader,
    device: torch.device,
    precision: str = "bf16",  # "bf16" | "fp16" | "fp32"
) -> torch.Tensor:
    model = model.to(device).eval()

    if device.type == "cuda":
        if precision == "fp32":
            amp_ctx = torch.cuda.amp.autocast(enabled=False)
        else:
            dtype = torch.bfloat16 if precision == "bf16" else torch.float16
            amp_ctx = torch.amp.autocast(device_type="cuda", dtype=dtype)
    else:
        amp_ctx = torch.cuda.amp.autocast(enabled=False)

    out_chunks = []
    with amp_ctx:
        for x in dl:  # x: [B,3,H,W]
            x = x.to(device, non_blocking=True)
            y = model(x)
            if isinstance(y, dict):
                y = next(v for v in y.values() if torch.is_tensor(v))
            out_chunks.append(y.flatten(1).to(torch.float32).cpu())

    return torch.cat(out_chunks, dim=0)


def atomic_torch_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# -----------------------
# Main
# -----------------------
def main():
    ap = argparse.ArgumentParser(
        description="Extract UNI patch features and save features.pt, c_idx.txt, adj_s.pt.")
    ap.add_argument("--batch_size", default=128, type=int, help="Batch size of dataloader")
    ap.add_argument("--num_workers", default=0, type=int, help="Number of workers for dataloader")
    ap.add_argument("--dataset", default=None, type=str, required=True, help="Glob path to WSI patch folders")
    ap.add_argument("--output", default=None, type=str, required=True, help="Output root (graph folder root)")
    ap.add_argument("--out-subdir", default=None, type=str, required=True, help="Subdirectory (dataset) name under output.")
    ap.add_argument("--tol", type=int, default=1, help="Neighborhood tolerance (|dx|<=tol & |dy|<=tol).")
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16",
                    help="AMP precision on GPU (features are saved as float32).")
    ap.add_argument("--overwrite", action="store_true", help="Recompute even if features.pt exists.")
    ap.add_argument("--pin-memory", action="store_true", help="Pin memory in dataloader (recommended on CUDA).")
    ap.add_argument("--prefetch-factor", type=int, default=4, help="Prefetch factor (only if num_workers>0).")
    ap.add_argument("--meta", action="store_true", help="Write a meta.json under output root (once).")
    args = ap.parse_args()

    device = default_device()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    out_root = Path(args.output).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # load UNI
    model = timm.create_model(
        "hf-hub:MahmoodLab/UNI",
        pretrained=True,
        init_values=1e-5,
        dynamic_img_size=False,
    )

    # timm eval transform (deterministic)
    cfg = resolve_data_config(model.pretrained_cfg, model=model)
    transform = create_transform(**cfg, is_training=False)

    if args.meta:
        meta_path = out_root / "meta.json"
        if not meta_path.exists():
            meta = {
                "encoder": "UNI",
                "timm_model": "hf-hub:MahmoodLab/UNI",
                "timm_version": getattr(timm, "__version__", "unknown"),
                "torch_version": torch.__version__,
                "device": str(device),
                "precision": args.precision,
                "transform_config": {
                    "input_size": cfg.get("input_size", None),
                    "interpolation": cfg.get("interpolation", None),
                    "crop_pct": cfg.get("crop_pct", None),
                    "mean": cfg.get("mean", None),
                    "std": cfg.get("std", None),
                },
                "edge_tol": args.tol,
                "structure": f"<output>/{args.out_subdir}/<wsi>/{{features.pt,c_idx.txt,adj_s.pt(edge_index)}}",
            }
            meta_path.write_text(json.dumps(meta, indent=2))

    # enumerate WSI patch dirs
    bags_list = sorted(glob.glob(args.dataset))
    if not bags_list:
        raise SystemExit(f"No WSI folders matched --dataset glob: {args.dataset}")

    print(f"Found {len(bags_list)} WSI folders.")

    for i, wsi_dir in enumerate(bags_list, start=1):
        wsi_dir = str(Path(wsi_dir).resolve())
        file_name = Path(wsi_dir).name

        patch_paths = list_patches_dir(wsi_dir)
        if len(patch_paths) < 1:
            print(f"[skip] {file_name}: no patches found")
            continue

        out_dir = out_root / args.out_subdir / file_name
        out_dir.mkdir(parents=True, exist_ok=True)

        feats_path = out_dir / "features.pt"
        cidx_path = out_dir / "c_idx.txt"
        adj_path = out_dir / "adj_s.pt"

        if feats_path.exists() and not args.overwrite:
            print(f"[skip] {file_name}: features.pt exists")
            if not cidx_path.exists():
                coords = save_c_idx_txt(cidx_path, patch_paths)
            else:
                coords = None
            if not adj_path.exists():
                if coords is None:
                    coords = []
                    with open(cidx_path, "r") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            nums = re.findall(r"-?\d+", line)
                            coords.append((int(nums[-2]), int(nums[-1])))
                edge_index = build_edge_index_from_coords(coords, tol=args.tol)
                atomic_torch_save({"edge_index": edge_index}, adj_path)
            continue

        # write coords
        coords = save_c_idx_txt(cidx_path, patch_paths)

        # build sparse edges and save to adj_s.pt
        edge_index = build_edge_index_from_coords(coords, tol=args.tol)
        atomic_torch_save({"edge_index": edge_index}, adj_path)

        # dataloader
        ds = PatchDatasetPIL(patch_paths, transform)

        def _worker_init(_):
            torch.set_num_threads(1)

        dl = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
            pin_memory=args.pin_memory and (device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
            worker_init_fn=_worker_init if args.num_workers > 0 else None,
        )

        print(f"[{i}/{len(bags_list)}] {file_name}: patches={len(patch_paths)} | extracting UNI features...")
        feats = extract_features(model, dl, device=device, precision=args.precision)  # [N,D] float32 CPU

        # sanity check: features rows should match coords count
        if feats.shape[0] != len(coords):
            raise RuntimeError(
                f"{file_name}: feature count mismatch (features={feats.shape[0]} vs coords={len(coords)}). "
                f"Check patch sorting / naming."
            )

        atomic_torch_save(feats, feats_path)
        print(
            f"[OK] {file_name} -> {out_dir} | features={tuple(feats.shape)} | edges={edge_index.shape[1]}"
        )

    print("Done.")


if __name__ == "__main__":
    main()