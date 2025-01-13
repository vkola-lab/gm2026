import pandas as pd
import numpy as np
import torch
from torch_geometric.utils import to_dense_adj
from PIL import Image
import cv2
import tifffile as tff


# def add_padding(x, edge_index, batch):
    
#     node_nums = batch.unique(return_counts=True)[1]
#     batch_size = len(node_nums)
#     max_node_num = node_nums.max().item()

#     # padded adjs
#     adjs = to_dense_adj(edge_index, batch)
    
#     masks = torch.zeros(batch_size, max_node_num)
#     batch_node_feat = torch.zeros(batch_size, max_node_num, 512)

#     cum_node_num = 0
#     for i in range(batch_size):
#         cur_node_num = node_nums[i].item()
        
#         # padded node features
#         tmp_node_fea = x[cum_node_num:cum_node_num+cur_node_num, :]
#         batch_node_feat[i, 0:cur_node_num] = tmp_node_fea
        
#         # padded masks
#         masks[i, 0:cur_node_num] = 1
        
#         cum_node_num += cur_node_num

#     return batch_node_feat.to(x.device), adjs, masks.to(x.device)



def get_graph_info(x, edge_index, batch, dim=768):
    
    node_nums = batch.unique(return_counts=True)[1]
    batch_size = len(node_nums)
    max_node_num = node_nums.max().item()

    # padded adjs
    adjs = to_dense_adj(edge_index, batch)
    
    masks = torch.zeros(batch_size, max_node_num)
    batch_node_feat = torch.zeros(batch_size, max_node_num, dim)

    cum_node_num = 0
    for i in range(batch_size):
        cur_node_num = node_nums[i].item()
        
        # padded node features
        tmp_node_fea = x[cum_node_num:cum_node_num+cur_node_num, :]
        batch_node_feat[i, 0:cur_node_num] = tmp_node_fea
        
        # padded masks
        masks[i, 0:cur_node_num] = 1
        
        cum_node_num += cur_node_num

    return batch_node_feat.to(x.device), adjs, masks.to(x.device)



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
        cur_coords = coords[selected_nodes_idx,:] #[coords[n] for n in selected_nodes_idx]
        subgraph_coords[i] = cur_coords
        subgraph_adjs[i,:,:] = adj_matrix(cur_coords)
        subgraph_edge_index.append(get_edge_index(subgraph_adjs[i,:,:]))
        # cur_edge_index = edge_index[:,~sum(edge_index==i for i in torch.tensor(selected_nodes_idx)).bool().any(axis=0)]
        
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
    # adj_s = adj_s.cuda()

    return adj_s


def get_edge_index(adj):
    return torch.transpose(adj.nonzero(),0,1)


def get_patholgst_annot(file_name, pathologist_name):
    ori = Image.open(f'annotation/images-{pathologist_name}/{file_name}-annotations.png').convert('RGB')
    ori_resized = ori.resize((ori.size[0]//10, ori.size[1]//10)) # downsample t0 0.1X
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