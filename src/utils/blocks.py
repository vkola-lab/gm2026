import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from utils.layers import *


class GCNBlock(nn.Module):
    def __init__(self, input_dim, output_dim, bn=0, add_self=0, normalize_embedding=0,
            dropout=0.0, relu=0, bias=True):
        super(GCNBlock,self).__init__()
        self.add_self = add_self
        self.dropout = dropout
        self.relu=relu
        self.bn=bn
        if dropout > 0.001:
            self.dropout_layer = nn.Dropout(p=dropout)
        if self.bn:
            self.bn_layer = nn.BatchNorm1d(output_dim)

        self.normalize_embedding = normalize_embedding
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim).cuda())
        nn.init.xavier_normal_(self.weight)
        if bias:
            self.bias = nn.Parameter(torch.zeros(output_dim).cuda())
        else:
            self.bias = None

    def forward(self, x, adj, mask):
        y = torch.matmul(adj, x)
        if self.add_self:
            y += x
        y = torch.matmul(y,self.weight)
        if self.bias is not None:
            y = y + self.bias
        if self.normalize_embedding:
            y = F.normalize(y, p=2, dim=2)
        if self.bn:
            index=mask.sum(dim=1).long().tolist()
            bn_tensor_bf=mask.new_zeros((sum(index),y.shape[2]))
            bn_tensor_af=mask.new_zeros(*y.shape)
            start_index=[]
            ssum=0
            for i in range(x.shape[0]):
                start_index.append(ssum)
                ssum+=index[i]
            start_index.append(ssum)
            for i in range(x.shape[0]):
                bn_tensor_bf[start_index[i]:start_index[i+1]]=y[i,0:index[i]]
            bn_tensor_bf=self.bn_layer(bn_tensor_bf)
            for i in range(x.shape[0]):
                bn_tensor_af[i,0:index[i]]=bn_tensor_bf[start_index[i]:start_index[i+1]]
            y=bn_tensor_af
        if self.dropout > 0.001:
            y = self.dropout_layer(y)
        if self.relu=='relu':
            y=nn.functional.relu(y)
        elif self.relu=='lrelu':
            y=nn.functional.leaky_relu(y,0.1)
        return y
    
    
    
class Mlp(nn.Module):     # 1 hidden layer
    def __init__(self, in_features, hidden_nodes, drop=0.1):
        super().__init__()
        self.fc1 = Linear(in_features, hidden_nodes)
        self.fc2 = Linear(hidden_nodes, 1)
        # self.fc3 = Linear(hidden_features2, out_features)
        self.act = ReLU()
        self.sig = Sigmoid()
        self.drop = Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        # x = self.act(x)
        x = self.drop(x)
        # x = self.fc3(x)
        # x = self.drop(x)
        x = self.sig(x)
        x = torch.squeeze(x, dim=1)
        return x

    def relprop(self, cam, **kwargs):
        cam = self.sig.relprop(cam, **kwargs)
        # cam = self.drop.relprop(cam, **kwargs)
        # cam = self.fc3.relprop(cam, **kwargs)
        cam = self.drop.relprop(cam, **kwargs)
        # cam = self.act.relprop(cam, **kwargs)
        cam = self.fc2.relprop(cam, **kwargs)
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.act.relprop(cam, **kwargs)
        cam = self.fc1.relprop(cam, **kwargs)
        return cam



class FCBlock(nn.Module):     # 1 hidden layer
    def __init__(self, in_features, hidden_nodes, out_features, drop=0.1):
        super().__init__()
        self.fc1 = Linear(in_features, hidden_nodes)
        self.fc2 = Linear(hidden_nodes, out_features)
        self.act = ReLU()
        # self.sig = Sigmoid()
        self.drop = Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.act(x)
        x = self.drop(x)
        return x

    def relprop(self, cam, **kwargs):
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.act.relprop(cam, **kwargs)
        cam = self.fc2.relprop(cam, **kwargs)
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.act.relprop(cam, **kwargs)
        cam = self.fc1.relprop(cam, **kwargs)
        return cam
    


class BaseMlp(nn.Module):     # 2 hidden layers
    def __init__(self, in_features, hidden_nodes1, hidden_nodes2, drop=0.1):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = Linear(in_features, hidden_nodes1)
        self.fc2 = Linear(hidden_nodes1, hidden_nodes2)
        self.fc3 = Linear(hidden_nodes2, 1)
        self.act = ReLU()
        self.sig = Sigmoid()
        self.drop = Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc3(x)
        x = self.drop(x)
        x = self.sig(x)
        # x = torch.squeeze(x, dim=1)
        return x

    def relprop(self, cam, **kwargs):
        cam = self.sig.relprop(cam, **kwargs)
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.fc3.relprop(cam, **kwargs)
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.act.relprop(cam, **kwargs)
        cam = self.fc2.relprop(cam, **kwargs)
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.act.relprop(cam, **kwargs)
        cam = self.fc1.relprop(cam, **kwargs)
        return cam



class MILBlock(nn.Module):
    def __init__(self, input_dim, hidden1, hidden2, hidden3, bn=0, add_self=0, normalize_embedding=0, 
                 dropout=0.1, relu=0, bias=True, size=30):
        super().__init__()
        self.input_dim = input_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.hidden3 = hidden3
        self.bn = bn
        self.add_self = add_self
        self.normalize_embedding = normalize_embedding
        self.dropout = dropout
        self.relu = relu
        self.bias = bias
        self.size = size
        
        self.conv1 = GCNBlock(self.input_dim, self.hidden1, self.bn, self.add_self, self.normalize_embedding, self.dropout, relu='relu')
        self.conv2 = GCNBlock(self.hidden1, self.hidden2, self.bn, self.add_self, self.normalize_embedding, self.dropout, relu='relu')
        self.conv3 = GCNBlock(self.hidden2, self.hidden3, self.bn, self.add_self, self.normalize_embedding, self.dropout, relu='relu')
        self.pool = AvgPool2d(kernel_size=(self.size,1), stride=1)
        # self.pool = AdaptiveAvgPool3d((-1,1,self.hidden3))
        
    def forward(self, x, adj, mask):
        x = self.conv1(x, adj, mask)
        x = self.conv2(x, adj, mask)
        x = self.conv3(x, adj, mask)
        x = self.pool(x)
        return x



class PoolMlp(nn.Module):
    def __init__(self, in_features, hidden_features1, hidden_features2, out_features, drop=0.1):
        super().__init__()
        self.pool = AdaptiveAvgPool2d((1, in_features))
        self.fc1 = Linear(in_features, hidden_features1)
        self.fc2 = Linear(hidden_features1, hidden_features2)
        self.fc3 = Linear(hidden_features2, out_features)
        self.act = ReLU()
        self.drop = Dropout(drop)

    def forward(self, x):
        x = self.pool(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc3(x)
        x = self.drop(x)
        return x

    def relprop(self, cam, **kwargs):
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.fc3.relprop(cam, **kwargs)
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.act.relprop(cam, **kwargs)
        cam = self.fc2.relprop(cam, **kwargs)
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.act.relprop(cam, **kwargs)
        cam = self.fc1.relprop(cam, **kwargs)
        cam = self.pool.relprop(cam, **kwargs)
        return cam
    



class PoolMlp0(nn.Module):
    def __init__(self, in_features, hidden_features1, hidden_features2, out_features, drop=0.1):
        super().__init__()
        self.pool = AdaptiveAvgPool1d((in_features,))
        self.fc1 = Linear(in_features, hidden_features1)
        self.fc2 = Linear(hidden_features1, hidden_features2)
        self.fc3 = Linear(hidden_features2, out_features)
        self.act = ReLU()
        self.drop = Dropout(drop)

    def forward(self, x):
        x = self.pool(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc3(x)
        x = self.drop(x)
        return x

    def relprop(self, cam, **kwargs):
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.fc3.relprop(cam, **kwargs)
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.act.relprop(cam, **kwargs)
        cam = self.fc2.relprop(cam, **kwargs)
        cam = self.drop.relprop(cam, **kwargs)
        cam = self.act.relprop(cam, **kwargs)
        cam = self.fc1.relprop(cam, **kwargs)
        cam = self.pool.relprop(cam, **kwargs)
        return cam
    


class GeneralAttention(nn.Module):
    def __init__(self, input_dim_q, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** (-0.5)

        # A = Q*K^T
        self.matmul1 = einsum('bhid,bhjd->bhij')
        # attn = A*V
        self.matmul2 = einsum('bhij,bhjd->bhid')

        self.Wq = Linear(input_dim_q, dim, bias=qkv_bias)
        self.Wk = Linear(dim, dim, bias=qkv_bias)
        self.Wv = Linear(dim, dim, bias=qkv_bias)
        # self.qkv = Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = Dropout(attn_drop)
        self.proj = Linear(dim, dim)
        self.proj_drop = Dropout(proj_drop)
        self.softmax = Softmax(dim=-1)

        self.attn_cam = None
        self.attn = None
        self.v = None
        self.v_cam = None
        self.attn_gradients = None

    def get_attn(self):
        return self.attn

    def save_attn(self, attn):
        self.attn = attn

    def save_attn_cam(self, cam):
        self.attn_cam = cam

    def get_attn_cam(self):
        return self.attn_cam

    def get_v(self):
        return self.v

    def save_v(self, v):
        self.v = v

    def save_v_cam(self, cam):
        self.v_cam = cam

    def get_v_cam(self):
        return self.v_cam

    def save_attn_gradients(self, attn_gradients):
        self.attn_gradients = attn_gradients

    def get_attn_gradients(self):
        return self.attn_gradients

    def forward(self, x1, x2):                     # x1->k, x2->q
        b, n, _, h = *x1.shape, self.num_heads     # b: batch_size, n: input_dim_k, h: head, d: head_dim
        q = self.Wq(x2)           # q: (1xn_gene)x(n_genexdim)=1xdim
        k = self.Wk(x1)           # k: (n_clusterxdim)x(dimxdim)=n_clusterxdim
        v = self.Wv(x1)
        q = rearrange(q, 'b n (h d) -> b h n d', h=h)
        k = rearrange(k, 'b n (h d) -> b h n d', h=h)
        v = rearrange(v, 'b n (h d) -> b h n d', h=h)

        self.save_v(v)

        dots = self.matmul1([q, k]) * self.scale    # b h n1 n2

        attn = self.softmax(dots)
        attn = self.attn_drop(attn)

        # Get attention
        # if False:
        #     from os import path
        #     if not path.exists('att_1.pt'):
        #         torch.save(attn, 'att_1.pt')
        #     elif not path.exists('att_2.pt'):
        #         torch.save(attn, 'att_2.pt')
        #     else:
        #         torch.save(attn, 'att_3.pt')

        #comment in training
        # if x.requires_grad:
        #     self.save_attn(attn)
        #     attn.register_hook(self.save_attn_gradients)

        out = self.matmul2([attn, v])
        out = rearrange(out, 'b h n d -> b n (h d)')

        out = self.proj(out)
        out = self.proj_drop(out)
        return out

    # def relprop(self, cam, **kwargs):
    #     cam = self.proj_drop.relprop(cam, **kwargs)
    #     cam = self.proj.relprop(cam, **kwargs)
    #     cam = rearrange(cam, 'b n (h d) -> b h n d', h=self.num_heads)

    #     # attn = A*V
    #     (cam1, cam_v)= self.matmul2.relprop(cam, **kwargs)
    #     cam1 /= 2
    #     cam_v /= 2

    #     self.save_v_cam(cam_v)
    #     self.save_attn_cam(cam1)

    #     cam1 = self.attn_drop.relprop(cam1, **kwargs)
    #     cam1 = self.softmax.relprop(cam1, **kwargs)

    #     # A = Q*K^T
    #     (cam_q, cam_k) = self.matmul1.relprop(cam1, **kwargs)
    #     cam_q /= 2
    #     cam_k /= 2

    #     cam_qkv = rearrange([cam_q, cam_k, cam_v], 'qkv b h n d -> b n (qkv h d)', qkv=3, h=self.num_heads)
    #     # cam_qkv = rearrange([cam_q, cam_k, cam_v], 'b (qkv n h d) -> qkv b n h d', qkv=3, n=1, h=self.num_heads)

    #     return self.qkv.relprop(cam_qkv, **kwargs)


class GeneMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn2 = nn.LayerNorm(hidden_dim // 2)
        self.fc_out = nn.Linear(hidden_dim // 2, 1)   # single logit output
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Expect x shape: [batch_size, input_dim]
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)

        logit = self.fc_out(x)  # shape: [batch_size, 1]
        return logit.squeeze(-1)  # shape: [batch_size]