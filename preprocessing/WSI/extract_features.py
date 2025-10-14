import os
import sys
import math
import json
import time
import shutil
import argparse
from pathlib import Path
from typing import List

import torch
from torch.utils.data import Dataset, DataLoader

import timm
from timm.data import resolve_data_config, create_transform

try:
    from torchvision.io import read_image
    import torchvision.transforms.v2 as T
    from torchvision.transforms import InterpolationMode
    _HAS_TV2 = True
except Exception:
    _HAS_TV2 = False

from tqdm.auto import tqdm


# cache
os.environ["HF_HOME"] = "cache/huggingface"
os.environ["HF_HUB_CACHE"] = "cache/huggingface/hub"
os.environ["TRANSFORMERS_CACHE"] = "cache/huggingface/transformers"
os.environ["HF_DATASETS_CACHE"] = "cache/huggingface/datasets"
os.environ["HF_MODULES_CACHE"] = "cache/huggingface/modules"


# utilities
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".jfif"}

def list_patches(p: Path) -> List[Path]:
    return sorted([q for q in p.iterdir() if q.is_file() and q.suffix.lower() in IMG_EXTS])

def safe_symlink(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)

def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# datasets
class PatchDatasetPIL(Dataset):
    from PIL import Image
    def __init__(self, paths: List[Path], transform):
        self.paths = sorted(paths)
        self.tf = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        from PIL import Image
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img)       # [3,H,W]

def make_v2_eval_transform_from_timm_cfg(model):
    if not _HAS_TV2:
        raise RuntimeError("torchvision v2 transforms not available.")
    cfg = resolve_data_config(model.pretrained_cfg, model=model)
    img_size = cfg.get("input_size", (3, 224, 224))[-1]
    crop_pct = float(cfg.get("crop_pct", 0.875))
    resize_size = int(math.ceil(img_size / crop_pct))
    interp = InterpolationMode.BICUBIC if "bicubic" in str(cfg.get("interpolation", "bicubic")).lower() else InterpolationMode.BILINEAR
    mean = cfg.get("mean", (0.485, 0.456, 0.406))
    std  = cfg.get("std",  (0.229, 0.224, 0.225))
    return T.Compose([
        T.Resize(resize_size, interpolation=interp, antialias=True),
        T.CenterCrop(img_size),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=mean, std=std),
    ])

class PatchDatasetV2(Dataset):
    def __init__(self, paths: List[Path], transform):
        self.paths = sorted(paths)
        self.tf = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        x = read_image(str(self.paths[i]))     # [C,H,W]
        if x.shape[0] == 1:
            x = x.repeat(3, 1, 1)
        return self.tf(x)

def save_coords(txt_file, csv_file_path):
    csv_file_path = sorted(csv_file_path)
    for path in csv_file_path:
        x, y = path.split('/')[-1].split('.')[0].split('_')
        txt_file.writelines(str(x) + '\t' + str(y) + '\n')
    txt_file.close()

def adj_matrix(csv_file_path, tol=1):

    csv_file_path = sorted(csv_file_path)
    total = len(csv_file_path)
    adj_s = np.zeros((total, total), dtype=np.float32)

    coords = []
    for path in csv_file_path:
        fname = os.path.basename(path)
        x_str, y_str = os.path.splitext(fname)[0].split("_")
        coords.append((int(x_str), int(y_str)))

    for i, (x_i, y_i) in enumerate(coords[:-1]):
        for j in range(i + 1, total):
            x_j, y_j = coords[j]
            if abs(x_i - x_j) <= tol and abs(y_i - y_j) <= tol:
                adj_s[i, j] = 1.0
                adj_s[j, i] = 1.0

    return torch.from_numpy(adj_s)


# feature extraction
@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    dl: DataLoader,
    device: torch.device,
    precision: str = "bf16",
    show_progress: bool = True,
):
    model = model.to(device).eval()

    if precision == "fp32":
        amp_ctx = torch.cuda.amp.autocast(enabled=False)
    else:
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=dtype) if device.type == "cuda" else torch.cuda.amp.autocast(enabled=False)

    it = tqdm(dl, total=len(dl), desc="Extract", leave=True) if show_progress else dl
    out_chunks = []
    with amp_ctx:
        for x in it:     # x: [B,3,H,W]
            x = x.to(device, non_blocking=True)
            y = model(x)
            if isinstance(y, dict):
                y = next(v for v in y.values() if torch.is_tensor(v))
            out_chunks.append(y.flatten(1).to(torch.float32).cpu())

    return torch.cat(out_chunks, dim=0)      # [N, D]


# main
def main():
    ap = argparse.ArgumentParser(description="Extract patch features per WSI.")
    ap.add_argument("--patch-root", required=True, help="Patch image root with the SAME fold/WSI relative layout as old-root.")
    ap.add_argument("--new-root",  required=True, help="Output root for patch features.")
    ap.add_argument("--backend", choices=["pil", "v2"], default="pil", help="Image pipeline: 'pil' (timm create_transform) or 'v2' (read_image+transforms v2).")
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16", help="AMP dtype for speed; stored features are float32.")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--prefetch-factor", type=int, default=8)
    ap.add_argument("--no-pin-memory", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="Recompute even if features.pt exists.")
    ap.add_argument("--max-wsis", type=int, default=None, help="Process at most N WSIs (debug).")
    ap.add_argument("--dry-run", action="store_true", help="List targets only; no extraction.")
    args = ap.parse_args()

    patch_root = Path(args.patch_root).resolve()
    new_root  = Path(args.new_root).resolve()
    new_root.mkdir(parents=True, exist_ok=True)

    device = default_device()
    torch.backends.cudnn.benchmark = True

    model = timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True, init_values=1e-5, dynamic_img_size=False)

    if args.backend == "pil":
        cfg = resolve_data_config(model.pretrained_cfg, model=model)
        transform = create_transform(**cfg, is_training=False)
        DatasetCls = PatchDatasetPIL
    else:
        if not _HAS_TV2:
            print("ERROR: torchvision v2 not available; install a recent torchvision or use --backend pil", file=sys.stderr)
            sys.exit(1)
        transform = make_v2_eval_transform_from_timm_cfg(model)
        DatasetCls = PatchDatasetV2

    model = model.to(device).eval()

    meta_path = new_root / "meta.json"
    if not meta_path.exists():
        meta = {
            "encoder": "UNI",
            "timm_model": "hf-hub:MahmoodLab/UNI",
            "timm_version": getattr(timm, "__version__", "unknown"),
            "torch_version": torch.__version__,
            "torchvision_v2": bool(_HAS_TV2),
            "backend": args.backend,
            "precision": args.precision,
            "transform_config": {
                "input_size": resolve_data_config(model.pretrained_cfg, model=model).get("input_size", None),
                "interpolation": resolve_data_config(model.pretrained_cfg, model=model).get("interpolation", None),
                "crop_pct": resolve_data_config(model.pretrained_cfg, model=model).get("crop_pct", None),
            },
        }
        meta_path.write_text(json.dumps(meta, indent=2))

    candidate_dirs = sorted([d for d in patch_root.rglob("*") if d.is_dir()])
    wsi_dirs = []
    for d in candidate_dirs:
        patch_paths = list_patches(d)
        if patch_paths:
            rel = d.relative_to(patch_root)
            wsi_dirs.append((d, rel, patch_paths))

    if args.max_wsis:
        wsi_dirs = wsi_dirs[: args.max_wsis]

    print(f"Found {len(wsi_dirs)} WSI folders with patches.")

    total_patches = 0
    t_start = time.time()

    for patch_dir, rel, patch_paths in wsi_dirs:
        new_dir = new_root / rel
        new_dir.mkdir(parents=True, exist_ok=True)

        out_feat = new_dir / "features.pt"
        out_cidx = new_dir / "c_idx.txt"
        out_adj  = new_dir / "adj_s.pt"

        if out_feat.exists() and not args.overwrite:
            print(f"[skip] {rel} → features.pt exists")
            continue

        if not patch_paths:
            print(f"[warn] No patches in {patch_dir}; skipping")
            continue

        if args.dry_run:
            print(f"[dry-run] {rel}: {len(patch_paths)} patches")
            continue

        try:
            if args.overwrite or (not out_cidx.exists()):
                tmp_cidx = out_cidx.with_suffix(".txt.tmp")
                with open(tmp_cidx, "w") as f:
                    save_coords(f, patch_paths)
                os.replace(tmp_cidx, out_cidx)
        except Exception as e:
            print(f"[warn] Failed to write c_idx.txt for {rel}: {e}")

        try:
            if args.overwrite or (not out_adj.exists()):
                adj_s = adj_matrix(patch_paths)
                tmp_adj = out_adj.with_suffix(".pt.tmp")
                torch.save(adj_s, tmp_adj)
                os.replace(tmp_adj, out_adj)
        except Exception as e:
            print(f"[warn] Failed to build/save adj_s.pt for {rel}: {e}")

        ds = DatasetCls(patch_paths, transform)
        def _worker_init(_):
            torch.set_num_threads(1)
        dl = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=args.num_workers,
            pin_memory=not args.no_pin_memory and (device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
            worker_init_fn=_worker_init if args.num_workers > 0 else None,
        )

        print(
            f"[WSI] {rel} | patches={len(patch_paths)} | bs={args.batch_size} | "
            f"workers={args.num_workers} | backend={args.backend} | precision={args.precision}"
        )

        t0 = time.time()
        feats = extract_features(model, dl, device=device, precision=args.precision, show_progress=True)    # [N,D]
        dt = time.time() - t0
        total_patches += feats.shape[0]

        tmp_feat = out_feat.with_suffix(".pt.tmp")
        torch.save(feats, tmp_feat)
        os.replace(tmp_feat, out_feat)

        rate = feats.shape[0] / dt if dt > 0 else float("inf")
        print(f"[OK] {rel} → {out_feat} | shape={tuple(feats.shape)} | {dt:.2f}s ({rate:.1f} patches/s)")

    print(f"\nDone. WSIs: {len(wsi_dirs)} | Patches: {total_patches} | Elapsed: {time.time()-t_start:.2f}s")


if __name__ == "__main__":
    main()
