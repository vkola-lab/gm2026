import torch
import torch.nn as nn
from torch_geometric.nn import dense_mincut_pool
from torch_geometric.utils import subgraph
from typing import Any, Type, Union, Sequence
import math
import numpy as np
from icecream import ic
ic.disable()
Tensor = Type[torch.Tensor]

from ../utils/layers import *
from ../utils/blocks import *
from ../utils/helper import *



class Transformer(torch.nn.Module):

    def __init__(self,
        src_modalities: dict[str, dict[str, Any]],
        tgt_modalities: dict[str, dict[str, Any]],
        d_model: int,
        nhead: int,
        num_encoder_layers: int = 1,
        num_decoder_layers: int = 1,
        device: str = 'cpu',
        layers: int = 3,
        n_cluster: int = 50,
        criterion: nn.modules.loss = nn.BCEWithLogitsLoss(),
        use_token_norm: bool = True,
        use_transformer: bool = True,
        train_mean: Union[np.ndarray, torch.Tensor, Sequence[float]] = None,   # train gene mean
        train_std: Union[np.ndarray, torch.Tensor, Sequence[float]] = None,    # train gene std
    ) -> None:
        ''' ... '''
        super().__init__()

        torch.manual_seed(seed=234)
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.layers = layers
        self.src_modalities = src_modalities
        self.tgt_modalities = tgt_modalities
        self.device = device
        self.n_cluster = n_cluster
        self.criterion = criterion
        self.use_token_norm = use_token_norm
        self.use_transformer = use_transformer
        self.train_mean = train_mean
        self.train_std = train_std

        # embedding modules for source
        self.modules_emb_src = torch.nn.ModuleDict()
        for k, info in src_modalities.items():
            ic(k)
            for key, val in info.items():
                ic(key, val)
            if info['type'] == 'numerical':
                self.modules_emb_src[k] = torch.nn.Sequential(
                    FixedZScore(mean=self.train_mean, std=self.train_std),
                    Linear(info['shape'][0], d_model),
                    Dropout(p=0.2))
            elif info['type'] == 'imaging':
                self.modules_emb_src[k] = GraphPool(info['shape'][0], d_model, n_cluster, drop=0.2)
            else:     # unrecognized
                raise ValueError('{} is an unrecognized data modality'.format(k))

        # auxiliary embedding vectors for targets
        self.emb_aux = torch.nn.Parameter(
            torch.zeros(len(tgt_modalities), 1, d_model),
            requires_grad = True,
        )

        # layernorm before the transformer encoder
        self.pre_ln = torch.nn.LayerNorm(self.d_model)
        
        # transformer
        enc = torch.nn.TransformerEncoderLayer(
            self.d_model, self.nhead,
            dim_feedforward = 2*self.d_model,
            activation = 'gelu',
            dropout = 0.2,
            batch_first = True,
        )
        self.transformer = torch.nn.TransformerEncoder(enc, self.num_encoder_layers)

        # classifiers (binary only)
        self.modules_cls = torch.nn.ModuleDict()
        for k, info in tgt_modalities.items():
            if info['type'] == 'categorical' and info['num_categories'] == 2:
                self.modules_cls[k] = torch.nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Dropout(p=0.3), 
                    Linear(d_model, 1),
                )

            else:
                # unrecognized
                raise ValueError

    
    def forward(self,
        x: dict[str, object],
        mask: dict[str, bool],
        skip_embedding: dict[str, bool] | None = None,
        return_out_emb: bool = False,   # check intermediate embedding
        label: Tensor = None,
    ) -> dict[str, Tensor]:
        
        self._pool_mc = None
        self._pool_ortho = None

        out_emb = self.forward_emb(x, mask, skip_embedding)
        out_trf = self.forward_trf(out_emb, mask)
        out_cls = self.forward_cls(out_trf)
        
        for k in x.keys():
            if k=='gene' and not mask[k]:
                label = x[k]['label'].to(self.device)
            elif k!='gene' and not mask[k]:
                label = x[k].label.to(self.device)
            else:
                continue
            if label is not None:
                break
            
        tgt = list(self.modules_cls.keys())[0]
        logits = out_cls[tgt]            # [B]
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)
        logits = logits.clamp_(-20, 20)
        out_cls[tgt] = logits

        assert logits.ndim == 1, f"logits dim={logits.shape}"
        assert label.ndim == 1 and logits.shape == label.shape, f"{logits.shape} vs {label.shape}"

        if torch.jit.is_scripting() is False:  # avoid JIT complaints
            uniq = torch.unique(label.detach())
            assert set(uniq.tolist()) <= {0.0, 1.0}, f"Labels must be {{0,1}}, got {uniq.tolist()}"

        main_loss = self.criterion(logits, label.float())
        lambda_logit = 1e-3
        logit_pen = (logits ** 2).mean()

        lambda_mc = 1e-3
        lambda_ortho = 1e-3
        reg_loss  = 0.0

        pool_mc = getattr(self, "_pool_mc", None)
        if torch.is_tensor(pool_mc):
            # ensure scalar
            reg_loss += lambda_mc * (pool_mc if pool_mc.ndim == 0 else pool_mc.mean())

        pool_ortho = getattr(self, "_pool_ortho", None)
        if torch.is_tensor(pool_ortho):
            reg_loss += lambda_ortho * (pool_ortho if pool_ortho.ndim == 0 else pool_ortho.mean())

        loss = main_loss + lambda_logit * logit_pen + (reg_loss if isinstance(reg_loss, (float, int)) or torch.is_tensor(reg_loss) else 0.0)
        assert torch.is_tensor(loss) and loss.ndim == 0, f"Loss must be scalar, got shape {getattr(loss,'shape',None)}"
        
        if return_out_emb:
            return out_trf, out_cls, label, loss
        
        return out_cls, label, loss

    
    def forward_emb(self,
                    x: dict[str, object],
                    mask: dict[str, Tensor],
                    skip_embedding: dict[str, bool] | None = None,
                ) -> dict[str, Tensor]:
        
        out_emb = dict()
        for k in self.modules_emb_src.keys():
            if k=='gene':
                if (not mask[k]) and (not skip_embedding[k]):
                    gene_x = x[k].gene_features.to(self.device)
                    if gene_x.dim() == 2:
                        gene_x = gene_x.unsqueeze(1)         # -> [B, 1, G]
                    out_emb[k] = self.modules_emb_src[k](gene_x).squeeze(1)   # [B, d]
                    out_emb[k] = out_emb[k].nan_to_num(0.0, posinf=1e4, neginf=-1e4)
                elif (not mask[k]) and skip_embedding[k]:
                    out_emb[k] = x[k]['x'].to(self.device)
            elif k=='WSI':
                if (not mask[k]) and (not skip_embedding[k]):
                    img_emb, mc_loss, ortho_loss = self.modules_emb_src[k](x[k].x.to(self.device), x[k].edge_index.to(self.device), x[k].batch.to(self.device), x[k].num_graphs)    # [B, C, d]
                    img_emb = img_emb.nan_to_num(0.0, posinf=1e4, neginf=-1e4)
                    self._pool_mc = mc_loss
                    self._pool_ortho = ortho_loss
                    for i in range(self.n_cluster):
                        out_emb[f'patch{i}'] = img_emb[:, i, :]#.unsqueeze(dim=1)   # [B, d]
                elif (not mask[k]) and skip_embedding[k]:
                    pass
                else:
                    self._pool_mc = None
                    self._pool_ortho = None
            else:
                raise ValueError
        return out_emb
    

    def forward_trf(self,
        out_emb: dict[str, Tensor],
        mask: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        
        N = len(next(iter(out_emb.values())))  # batch size
        T = len(self.modules_cls)  # number of targets
        src_iter = self.modules_emb_src.keys()

        emb_src = torch.stack([o for o in out_emb.values()], dim=1)      # [B, S, d]
        assert emb_src.ndim == 3 and emb_src.size(-1) == self.d_model, f"emb_src {emb_src.shape}"
        emb_src = emb_src.nan_to_num(0.0, posinf=1e4, neginf=-1e4)

        if not self.use_transformer:
            return emb_src.mean(dim=1)        # [B, D]
        
        # normalize tokens (helps with graph-to-graph scale variation)
        if getattr(self, "use_token_norm", False):
            mu = emb_src.mean(dim=1, keepdim=True)
            std = emb_src.std(dim=1, keepdim=True).clamp_min(1e-6)
            emb_src = (emb_src - mu) / std

        # pre-LayerNorm before Transformer
        emb_src = self.pre_ln(emb_src)        # [B, S, d]
        
        # target embedding
        emb_tgt = self.emb_aux.transpose(0,1).expand(emb_src.size(0), -1, -1)    # [B, 1, d]
        
        # concatenate source embeddings and target embeddings
        emb_all = torch.cat([emb_tgt, emb_src], dim=1)              # [B, T+S, d]
        out = self.transformer(src=emb_all)                         # [B, T+S, d]

        return out[:, 0, :]   # [B, d]
    
    
    def forward_cls(self,
        out_trf: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        
        tgt_iter = self.modules_cls.keys()
        out_cls = {k: self.modules_cls[k](out_trf).squeeze(-1) for k in tgt_iter}
        return out_cls   # [B]
    


class GraphPool(nn.Module):

    def __init__(self, dim, hidden, n_cluster=50, drop=0.):
        super().__init__()
        self.dim = dim
        self.bn = 0
        self.add_self = 1
        self.normalize_embedding = 1
        
        self.conv1 = GCNBlock(dim, hidden, self.bn, self.add_self, self.normalize_embedding, dropout=drop, relu='relu')
        self.conv2 = GCNBlock(hidden, hidden, self.bn, self.add_self, self.normalize_embedding, dropout=drop, relu='relu')
        self.conv3 = GCNBlock(hidden, hidden, self.bn, self.add_self, self.normalize_embedding, dropout=drop, relu='relu')
        self.pool = Linear(hidden, n_cluster)
        self.fc = Linear(hidden, hidden)
        self.drop = Dropout(drop)

    def forward(self, x, edge_index, batch, batch_size=None):
        
        if batch_size is None:
            B = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        else:
            B = int(batch_size)

        if B == 0:
            # no graphs at all; shouldn't happen, but be safe
            out = x.new_zeros((0, self.pool.out_features, self.fc.out_features))
            mc_loss = x.new_zeros(())
            ortho_loss = x.new_zeros(())
            return out, mc_loss, ortho_loss
        
        counts = torch.bincount(batch, minlength=B)
        has_nodes = counts > 0
        valid_idx = torch.nonzero(has_nodes, as_tuple=True)[0]       # [B_valid]
        empty_idx = torch.nonzero(~has_nodes, as_tuple=True)[0]      # [B_empty]
        B_valid = int(valid_idx.numel())

        # if no valid graphs
        if B_valid == 0:
            n_cluster = self.pool.out_features
            hidden = self.fc.out_features
            out_full = x.new_zeros((B, n_cluster, hidden))
            mc_loss = x.new_zeros(())      # scalar 0.0 on the right device/dtype
            ortho_loss = x.new_zeros(())
            return out_full, mc_loss, ortho_loss

        # if all graphs are non-empty
        if has_nodes.all():
            
            node_feat, adj, mask = get_graph_info(x, edge_index, batch, self.dim, batch_size)
            x = mask.unsqueeze(2)*node_feat
            out = self.conv1(x, adj, mask)
            out = self.conv2(out, adj, mask)
            out = self.conv3(out, adj, mask)
            s = self.pool(out)
            out, mc_loss, ortho_loss, _ = dense_mincut_pool(out, adj, s, mask)
            out = self.fc(out)
            out = self.drop(out)

            out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
            mc_loss = torch.nan_to_num(mc_loss, nan=0.0, posinf=0.0, neginf=0.0)
            ortho_loss = torch.nan_to_num(ortho_loss, nan=0.0, posinf=0.0, neginf=0.0)
        
            return out, mc_loss, ortho_loss

        # if some graphs are empty:
        # filter to valid nodes/edges, run pooling, then scatter back
        # keep only nodes that belong to valid graphs
        keep_nodes = torch.isin(batch, valid_idx)
        x_sub = x[keep_nodes]

        # filter and reindex edges to the kept nodes
        edge_mask = keep_nodes[edge_index[0]] & keep_nodes[edge_index[1]]
        edge_index_sub = edge_index[:, edge_mask]
        # build a reindex map from old node ids -> new [0..N_sub)
        mapping = -torch.ones(x.size(0), dtype=torch.long, device=x.device)
        new_ids = torch.arange(keep_nodes.sum().item(), device=x.device)
        mapping[keep_nodes] = new_ids
        edge_index_sub = mapping[edge_index_sub]

        # rebuild a compact batch for the kept nodes
        batch_sub = batch[keep_nodes]
        # map original graph ids (valid_idx) to 0..B_valid-1
        graph_id_map = -torch.ones(B, dtype=torch.long, device=x.device)
        graph_id_map[valid_idx] = torch.arange(valid_idx.numel(), device=x.device)
        batch_sub = graph_id_map[batch_sub]
        B_valid = int(valid_idx.numel())

        # dense graph info for valid part
        node_feat, adj, mask = get_graph_info(x_sub, edge_index_sub, batch_sub, self.dim, B_valid)
        x_dense = mask.unsqueeze(2) * node_feat
        out_sub = self.conv1(x_dense, adj, mask)
        out_sub = self.conv2(out_sub, adj, mask)
        out_sub = self.conv3(out_sub, adj, mask)
        s_sub = self.pool(out_sub)

        out_sub, mc_loss, ortho_loss, _ = dense_mincut_pool(out_sub, adj, s_sub, mask)
        out_sub = self.fc(out_sub)
        out_sub = self.drop(out_sub)
        out_sub = torch.nan_to_num(out_sub, nan=0.0, posinf=1e4, neginf=-1e4)
        mc_loss = torch.nan_to_num(mc_loss, nan=0.0, posinf=0.0, neginf=0.0)
        ortho_loss = torch.nan_to_num(ortho_loss, nan=0.0, posinf=0.0, neginf=0.0)

        # scatter back to full batch (zeros for empty graphs)
        # out_sub: [B_valid, n_cluster, hidden]
        n_cluster = out_sub.size(1)
        hidden = out_sub.size(2)
        out_full = x.new_zeros((B, n_cluster, hidden))
        out_full[valid_idx] = out_sub

        return out_full, mc_loss, ortho_loss


if __name__ == '__main__':
    ''' for testing purpose only '''
    pass