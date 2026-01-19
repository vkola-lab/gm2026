import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_adj
from PIL import Image
import cv2
import tifffile as tff
from typing import Optional



def get_graph_info(x, edge_index, batch, dim=None, batch_size=None):

    device = x.device
    dtype  = x.dtype
    F = x.size(-1)
    if dim is not None:
        assert F == dim, f"Feature dim mismatch: x has {F}, dim={dim}"

    # number of graphs B and nodes per graph
    B_present = (int(batch.max().item()) + 1) if batch.numel() > 0 else 0
    B = int(batch_size) if (batch_size is not None) else B_present

    # counts length must be >= B so zero-node graphs get a slot
    counts = torch.bincount(batch, minlength=max(B, B_present)) if batch.numel() > 0 else torch.zeros(B, dtype=torch.long, device=device)
    if counts.numel() < B:
        # pad counts if user asked for a larger B
        pad = torch.zeros(B - counts.numel(), dtype=counts.dtype, device=counts.device)
        counts = torch.cat([counts, pad], dim=0)

    max_nodes = int(counts.max().item()) if B > 0 else 0

    # allocate on correct device/dtype
    node_feat = torch.zeros((B, max_nodes, F), device=device, dtype=dtype)
    mask      = torch.zeros((B, max_nodes),    device=device, dtype=torch.bool)

    # compute start indices per graph and fill
    # starts[b] = sum_{k<b} counts[k]
    if B > 0:
        starts = torch.cumsum(torch.cat([counts.new_zeros(1), counts[:-1]]), dim=0)
        for b in range(B):
            n = int(counts[b].item())
            if n == 0:
                continue
            sl = slice(int(starts[b].item()), int(starts[b].item()) + n)
            node_feat[b, :n] = x[sl]
            mask[b, :n] = True
    else:
        # nothing to fill
        starts = None  # keeps local variable for completeness

    # dense adjacency per graph
    # to_dense_adj returns shape [B_present_or_(max(batch)+1), N_max, N_max]
    if edge_index.numel() > 0 and max_nodes > 0:
        adjs_raw = to_dense_adj(edge_index, batch=batch, max_num_nodes=max_nodes).to(device=device)
    else:
        # no edges or no nodes → start with zeros of present size
        adjs_raw = torch.zeros((B_present, max_nodes, max_nodes), device=device, dtype=torch.float32)

    # pad zeros at the end if with a bigger B
    if adjs_raw.size(0) < B:
        pad_planes = torch.zeros((B - adjs_raw.size(0), max_nodes, max_nodes), device=device, dtype=adjs_raw.dtype)
        adjs = torch.cat([adjs_raw, pad_planes], dim=0)
    else:
        adjs = adjs_raw

    return node_feat, adjs, mask



def get_plain_graph_info(x, adj, batch):
    
    node_nums = batch.unique(return_counts=True)[1]
    batch_size = len(node_nums)
    node_num = torch.unique(node_nums)
    node_feat = torch.reshape(x, (batch_size, node_num, -1))
    adjs = torch.reshape(adj, (batch_size, node_num, node_num))
    masks = torch.ones(batch_size, node_num)

    return node_feat, adjs, masks.to(x.device)



def get_subgraphs(x, coords, subgraph_num=None, subgraph_size=30, ratio=1, seed=123):
    
    np.random.seed(seed)
    node_idx_list = list(range(x.shape[0]))
    if subgraph_num is None:
        subgraph_num = int(len(node_idx_list)*ratio/100.) + 1
    center_node_list = list(np.random.choice(node_idx_list, size=subgraph_num))
    subgraph_coords = torch.zeros((subgraph_num,subgraph_size,2))
    subgraph_node_feat = torch.zeros(subgraph_num, subgraph_size, 512)
    subgraph_adjs = torch.zeros(subgraph_num, subgraph_size, subgraph_size)
    subgraph_edge_index = []

    for i in range(subgraph_num):
        
        center_node_idx = center_node_list[i]
        distances = [torch.linalg.norm(coords[idx]-coords[center_node_idx]) for idx in node_idx_list]
        dist_dict = {idx:dist for idx, dist in zip (node_idx_list, distances)}
        
        selected_nodes_info = sorted(dist_dict.items(), key=lambda kv: kv[1])[:subgraph_size]
        selected_nodes_idx = [node_info[0] for node_info in selected_nodes_info]
        subgraph_node_feat[i] = x[selected_nodes_idx,:]
        cur_coords = coords[selected_nodes_idx,:]
        subgraph_coords[i] = cur_coords
        subgraph_adjs[i,:,:] = adj_matrix(cur_coords)
        subgraph_edge_index.append(get_edge_index(subgraph_adjs[i,:,:]))
        
    return subgraph_node_feat, subgraph_adjs, subgraph_edge_index, subgraph_coords



def get_coords(file_path, dtype=torch.float16):    # path of c_idx.txt
    
    df_patch = pd.read_csv(file_path, sep='\t', header=None)
    data = torch.tensor(df_patch.values, dtype=dtype)
    
    return data



def adj_matrix(coords):
    total = len(coords)
    adj_s = np.zeros((total, total))

    for i in range(total-1):
        x_i, y_i = coords[i]
        for j in range(i+1, total):
            x_j, y_j = coords[j]
            if abs(int(x_i)-int(x_j)) <=1 and abs(int(y_i)-int(y_j)) <= 1:
                adj_s[i][j] = 1
                adj_s[j][i] = 1

    adj_s = torch.from_numpy(adj_s)

    return adj_s


def get_edge_index(adj):
    return torch.transpose(adj.nonzero(),0,1)


def get_patholgst_annot(file_name, pathologist_name):
    ori = Image.open(f'annotation/images-{pathologist_name}/{file_name}-annotations.png').convert('RGB')
    ori_resized = ori.resize((ori.size[0]//10, ori.size[1]//10))
    annot_resized = np.array(ori_resized)
    return annot_resized


def get_overlaid_annot(file_name, pathologist_name, colors):
    annot_resized = get_patholgst_annot(file_name, pathologist_name)
    img = tff.imread(f'../../../SeaExpCIFS/PCGA/svs/{file_name}.svs')
    img_resized = cv2.resize(img, dsize=(annot_resized.shape[1], annot_resized.shape[0]), interpolation=cv2.INTER_CUBIC)
    combined_img = img_resized.copy()

    for i in range(img_resized.shape[0]):
        for j in range(img_resized.shape[1]):
            r, g, b = annot_resized[i][j]
            for r_th, g_th, b_th in colors:
                if r<r_th+10 and r>r_th-10 and g<g_th+10 and g>g_th-10 and b<b_th+10 and b>b_th-10:
                    combined_img[i][j] = (0,255,0)
                    
    return combined_img


class EarlyStopping:
    def __init__(self,
                 monitor: str = "val_loss",   # "val_loss" or "val_auroc"
                 mode: str = "min",           # "min" for loss, "max" for AUROC
                 patience: int = 8,
                 min_delta: float = 1e-3,
                 min_epochs: int = 10,
                 restore_best: bool = True):
        assert mode in ("min", "max")
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.min_epochs = min_epochs
        self.restore_best = restore_best

        self.best_score: Optional[float] = None
        self.best_epoch: Optional[int] = None
        self.best_state: Optional[dict] = None
        self.num_bad_epochs = 0

    def _is_better(self, current: float, best: float) -> bool:
        if self.mode == "min":
            return current < (best - self.min_delta)
        else:
            return current > (best + self.min_delta)

    def step(self, current: float, model: torch.nn.Module, epoch: int) -> bool:
        if self.best_score is None:
            self.best_score = current
            self.best_epoch = epoch
            if self.restore_best:
                self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return False

        if self._is_better(current, self.best_score):
            self.best_score = current
            self.best_epoch = epoch
            self.num_bad_epochs = 0
            if self.restore_best:
                self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.num_bad_epochs += 1

        if epoch + 1 >= self.min_epochs and self.num_bad_epochs >= self.patience:
            if self.restore_best and self.best_state is not None:
                model.load_state_dict(self.best_state, strict=True)
            return True  # stop
        return False


def to_jsonable(obj):
    # numpy scalar
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    # torch tensor
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0:
            return obj.item()
        return obj.detach().cpu().numpy().tolist()
    # numpy array
    if isinstance(obj, np.ndarray):
        if obj.ndim == 0:
            return obj.item()
        return obj.tolist()
    # basic types
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    # dict
    if isinstance(obj, dict):
        # copy into a brand-new dict to break shared references
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    # list/tuple
    if isinstance(obj, (list, tuple)):
        # copy into a brand-new list to break shared references
        return [to_jsonable(v) for v in obj]
    # fallback
    return str(obj)


def _as_dense_list(x):

    out = []

    def _to_dense_tensor(t):
        # numpy -> tensor
        if isinstance(t, np.ndarray):
            t = torch.from_numpy(t)

        # torch.Tensor (cover dense + all sparse layouts)
        if isinstance(t, torch.Tensor):
            # If already dense/strided, return as-is
            if t.layout == torch.strided:
                return t
            # Sparse layouts in PyTorch have .to_dense()
            return t.to_dense()

        # PyG / torch_sparse SparseTensor
        clsname = type(t).__name__
        if 'SparseTensor' in clsname:
            # torch_sparse.SparseTensor has .to_dense()
            if hasattr(t, 'to_dense'):
                return t.to_dense()
            # older: try converting to torch sparse first
            if hasattr(t, 'to_torch_sparse_csr_tensor'):
                return t.to_torch_sparse_csr_tensor().to_dense()

        raise TypeError(f"Unsupported embedding type: {type(t)} (value={repr(t)[:100]})")

    def _walk(obj):
        if obj is None:
            return
        if isinstance(obj, (list, tuple)):
            for it in obj:
                _walk(it)
        elif isinstance(obj, dict):
            for it in obj.values():
                _walk(it)
        else:
            # leaf
            dense = _to_dense_tensor(obj)
            out.append(dense)

    _walk(x)
    return out


def _safe_concat(tensors):

    tensors = [t for t in tensors if t.numel() > 0]
    if not tensors:
        raise ValueError("No tensors to concatenate after densifying/flattening.")

    norm = []
    for t in tensors:
        if t.dim() == 1:
            norm.append(t.unsqueeze(0))
        else:
            norm.append(t)
    tensors = norm

    same_batch = all(t.size(0) == tensors[0].size(0) for t in tensors)
    dim = -1 if same_batch and tensors[0].dim() >= 2 else 0

    try:
        return torch.cat(tensors, dim=dim)
    except RuntimeError as e:
        shapes = [tuple(t.shape) for t in tensors]
        raise RuntimeError(f"Concat failed on dim={dim} for shapes {shapes}: {e}")


def get_transformer_params(model: nn.Module):
    tx_params = []
    seen = set()

    # grab by common attribute names if present
    for name in ["transformer", "transformer_encoder", "encoder", "enc_tr", "tr", "tr_encoder"]:
        if hasattr(model, name):
            for p in getattr(model, name).parameters():
                if id(p) not in seen:
                    tx_params.append(p)
                    seen.add(id(p))

    # grab by module type (covers custom naming)
    for m in model.modules():
        if isinstance(m, (nn.TransformerEncoder, nn.TransformerEncoderLayer)):
            for p in m.parameters():
                if id(p) not in seen:
                    tx_params.append(p)
                    seen.add(id(p))

    return tx_params


# param groups: no weight decay on norms/bias
def is_no_decay(n):
    n = n.lower()
    return n.endswith("bias") or "layernorm" in n or "ln" in n or "norm" in n


def get_zscore_stats(dataloader, n_fold=5):   # gene loader only
    
    train_means = []
    train_stds = []

    with torch.no_grad():
        for i in range(n_fold):
            X_all = torch.cat([data['x'].cpu() for data in dataloader[i]], dim=0)
            X_all = X_all.squeeze(1)
            train_mean = X_all.mean(axis=0)
            train_std  = X_all.std(axis=0)
            train_means.append(train_mean)
            train_stds.append(train_std)

    return train_means, train_stds


def get_drop_p(epoch, ramp_start=4, ramp_end=12, p_final=0.30):
    """Linear ramp: 0.0 until ramp_start, then up to p_final by ramp_end."""
    if epoch < ramp_start:
        return 0.0
    if epoch >= ramp_end:
        return float(p_final)
    t = (epoch - ramp_start) / float(ramp_end - ramp_start)
    return float(p_final) * t


def compute_pos_weight_from_loader(loader, device):
    pos = 0
    neg = 0
    for batch in loader:
        y = batch.label
        pos += int((y == 1).sum().item())
        neg += int((y == 0).sum().item())
    pw = neg / max(pos, 1)
    return torch.tensor([pw], device=device, dtype=torch.float32), pos, neg