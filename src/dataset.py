import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset#, DataLoader
from torch_geometric.loader import DataLoader
from torch_geometric.data import Dataset as PGDataset
from torch_geometric.data import Data as PGData
import numpy as np
import pandas as pd
import os
import glob


cuda_loc = 0
MAP_LOCATION = f'cuda:{cuda_loc}'


#####################################
########### Data Classes ############
#####################################


class GeneDataset(Dataset):

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return self.data.shape[1]

    def __getitem__(self, idx):
        col = self.data.iloc[:,idx]
        case_id = col.name
        gene_data = torch.from_numpy(col.values[:-1].astype('float32'))
        gene_data = torch.unsqueeze(gene_data, 0)  # ?
        label = torch.tensor(col.values[-1], dtype=torch.int64)

        return {'x': gene_data, 'label': label, 'case_id': case_id}


class ImageDataset(Dataset):
    
    def __init__(self, features, labels, case_ids, transform=None):
        self.features = features
        self.labels = labels
        self.case_ids = case_ids
        self.transform = transform

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, index):
        feat = self.features[index]
        label = self.labels[index]
        case_id = self.case_ids[index]
        if self.transform:
            feat = self.transform(feat)

        return feat, label, case_id


class GraphDataset(PGDataset):
    
    def __init__(self, root, raw_data_path, out_dir, patch_size, model, transform=None, pre_transform=None, pre_filter=None):
        self.root = root
        self.raw_data_path = raw_data_path
        self.out_dir = out_dir
        self.patch_size = patch_size
        self.model = model
        super(GraphDataset, self).__init__(root, transform, pre_transform, pre_filter)

    @property
    def raw_file_names(self):
        return self.raw_data_path

    @property
    def processed_file_names(self):
        return glob.glob(f'{self.out_dir}/*.pt')

    def download(self):
        pass

    def process(self):

        self.data = pd.read_csv(self.raw_data_path)

        for index, row in enumerate(self.data.iterrows()):
            slide = row[1]
            # get case and slide id
            case_id = slide['case_id']
            # get node feature
            node_features = self._get_node_features(os.path.join(slide['path'], 'features.pt'))
            # get adjacency info
            edge_index = self._get_adjacency_info(os.path.join(slide['path'], 'adj_s.pt'))
            # get patch coords
            coords = get_coords(os.path.join(slide['path'], 'c_idx.txt'))
            # get label info
            label = torch.tensor(np.asarray(slide['label']))

            # Create data object
            data = PGData(x = node_features, 
                        edge_index = edge_index,
                        case_id = case_id,
                        coords = coords,
                        label = label)

            torch.save(data, f'{self.out_dir}/data_{index}.pt')


    def _get_node_features(self, feature_path):
        return torch.load(feature_path, map_location=MAP_LOCATION, weights_only=False)

    def _get_adjacency_info(self, adj_mat_path):
        obj = torch.load(adj_mat_path, map_location=MAP_LOCATION, weights_only=False)

        # dict with edge_index
        if isinstance(obj, dict) and "edge_index" in obj:
            return obj["edge_index"].long()  # [2, E]

        # sparse COO adjacency
        if isinstance(obj, torch.Tensor) and obj.is_sparse:
            return obj.coalesce().indices().long()  # [2, E]

        # dense legacy
        if isinstance(obj, torch.Tensor):
            return (obj != 0).nonzero(as_tuple=False).T.long()  # [2, E]

        raise ValueError(f"Unsupported adjacency in {adj_mat_path}")

    def len(self):
        return self.data.shape[0]

    def get(self, idx):
        data = torch.load(f'{self.out_dir}/data_{idx}.pt', map_location=MAP_LOCATION, weights_only=False)
        return data


class LoadGraphDataset(PGDataset):
    
    def __init__(self, root, raw_data_path, out_dir, transform=None, pre_transform=None, pre_filter=None):
        self.root = root
        self.raw_data_path = raw_data_path
        self.out_dir = out_dir
        super().__init__(root, transform, pre_transform, pre_filter)

    @property
    def raw_file_names(self):
        return self.raw_data_path

    @property
    def processed_file_names(self):
        return glob.glob(f'{self.out_dir}/*.pt')

    def download(self):
        pass

    def process(self):
        pass

    def len(self):
        return len(self.processed_file_names)

    def get(self, idx):
        data = torch.load(os.path.join(self.out_dir, f'data_{idx}.pt'), weights_only=False)
        return data



#####################################
########## Data Functions ###########
#####################################


def read_gene(basedir, batch_size=8, n_fold=5, train=True, external=False):   # basedir = gene_data/WSI_GE/csv
    
    if train:
        
        gene_train_loader = []
        gene_valid_loader = []
        
        for i in range(n_fold):
            df_gene_train = pd.read_csv(f'{basedir}/train{i}.csv', index_col=0)
            df_gene_valid = pd.read_csv(f'{basedir}/valid{i}.csv', index_col=0)
            gene_train_loader.append(DataLoader(GeneDataset(df_gene_train), batch_size=batch_size, shuffle=False))
            gene_valid_loader.append(DataLoader(GeneDataset(df_gene_valid), batch_size=batch_size, shuffle=False))
        
        return gene_train_loader, gene_valid_loader
        
    
    elif (not train) and (not external):
        
        gene_test_loader = []
        for i in range(n_fold):
            df_gene_test = pd.read_csv(f'{basedir}/test{i}.csv', index_col=0)
            gene_test_loader.append(DataLoader(GeneDataset(df_gene_test), batch_size=batch_size, shuffle=False))
            
        return gene_test_loader
    
    else:    # external testing; gene sets differ across folds
        
        gene_test_loader = []
        for i in range(n_fold):
            df_gene_test = pd.read_csv(f'{basedir}/fold{i}.csv', index_col=0)
            gene_test_loader.append(DataLoader(GeneDataset(df_gene_test), batch_size=batch_size, shuffle=False))
        
        return gene_test_loader
        
        
            

def read_image(graph=True, patch_size=128, model='ctrans', batch_size=8, n_fold=5, train=True, external=False):
    
    if graph:     # pyg dataset
        
        root = ''
        
        if train:
            
            img_train_loader = []
            img_valid_loader = []
        
            for i in range(n_fold):
                
                raw_data_path_train = f'/projectnb/vkolagrp/lingyixu/img_data/{model}/train{i}.csv'
                out_dir_train = f'/projectnb/vkolagrp/lingyixu/GraphDataset/{model}/WSI_GE_{patch_size}/train{i}'
                os.makedirs(out_dir_train, exist_ok=True)
                train_dataset = GraphDataset(root=root, raw_data_path=raw_data_path_train, out_dir=out_dir_train, patch_size=patch_size, model=model)                
                img_train_loader.append(DataLoader(train_dataset, batch_size=batch_size, shuffle=False))
                
                raw_data_path_valid = f'/projectnb/vkolagrp/lingyixu/img_data/{model}/valid{i}.csv'
                out_dir_valid = f'/projectnb/vkolagrp/lingyixu/GraphDataset/{model}/WSI_GE_{patch_size}/valid{i}'
                os.makedirs(out_dir_valid, exist_ok=True)
                valid_dataset = GraphDataset(root=root, raw_data_path=raw_data_path_valid, out_dir=out_dir_valid, patch_size=patch_size, model=model)
                img_valid_loader.append(DataLoader(valid_dataset, batch_size=batch_size, shuffle=False))
            
            return img_train_loader, img_valid_loader
        
        elif (not train) and (not external):
            
            img_test_loader = []
            
            for i in range(n_fold):
                
                raw_data_path_test = f'/projectnb/vkolagrp/lingyixu/img_data/{model}/test{i}.csv'
                out_dir_test = f'/projectnb/vkolagrp/lingyixu/GraphDataset/{model}/WSI_GE_{patch_size}/test{i}'
                os.makedirs(out_dir_test, exist_ok=True)
                test_dataset = GraphDataset(root=root, raw_data_path=raw_data_path_test, out_dir=out_dir_test, patch_size=patch_size, model=model)                
                img_test_loader.append(DataLoader(test_dataset, batch_size=batch_size, shuffle=False))
            
            return img_test_loader
        
        else:   # external testing
            
            raw_data_path_test = f'/projectnb/vkolagrp/lingyixu/img_data/{model}/external.csv'
            out_dir_test = f'/projectnb/vkolagrp/lingyixu/GraphDataset/{model}/external_WSI_{patch_size}'
            os.makedirs(out_dir_test, exist_ok=True)
            test_dataset = GraphDataset(root=root, raw_data_path=raw_data_path_test, out_dir=out_dir_test, patch_size=patch_size, model=model)
            img_test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
            
            return img_test_loader
    
    
    else:     # torch dataset - seems not use
    
        if train:
            
            df_info = pd.read_csv('he_graph_info_dysplasia.csv', index_col=0)
            df_splits = []
            train_slides = []
            valid_slides = []
            splitdir = 'splits/he_dysplasia/'
            
            for i in range(n_fold):
                df_split = pd.read_csv(splitdir+f'splits_{i}.csv', index_col=0)
                train_slides.append(list(df_split['train']))
                valid_slides.append(list(df_split.dropna()['valid']))
                df_splits.append(df_split)
            
            img_train_loader = []
            img_valid_loader = []
            
            for i in range(n_fold):
                img_train_loader.append(DataLoader(ImageDataset(*read_feat(df_info, train_slides[i], patch_size)), 
                                            batch_size=batch_size, shuffle=False))
                img_valid_loader.append(DataLoader(ImageDataset(*read_feat(df_info, valid_slides[i], patch_size)), 
                                            batch_size=batch_size, shuffle=False))
                
            return img_train_loader, img_valid_loader
        
        else:
            
            df_info = pd.read_csv('he_graph_info_dysplasia_val.csv', index_col=0)
            img_test_loader = DataLoader(ImageDataset(*read_feat(df_info, list(df_info.case_id), patch_size)), 
                                    batch_size=batch_size, shuffle=False)
            
            return img_test_loader


def load_image(out_dir, batch_size, n_fold=5, train=True, external=False):
    
    if train:
        
        img_train_loader = []
        img_valid_loader = []
        
        for i in range(n_fold):
            train_dataset = LoadGraphDataset(root='', raw_data_path='', out_dir=f'{out_dir}/train{i}')
            img_train_loader.append(DataLoader(train_dataset, batch_size=batch_size, shuffle=False))
            valid_dataset = LoadGraphDataset(root='', raw_data_path='', out_dir=f'{out_dir}/valid{i}')
            img_valid_loader.append(DataLoader(valid_dataset, batch_size=batch_size, shuffle=False))
            
        return img_train_loader, img_valid_loader
    
    elif (not train) and (not external):
        
        img_test_loader = []
        
        for i in range(n_fold):
            test_dataset = LoadGraphDataset(root='', raw_data_path='', out_dir=f'{out_dir}/test{i}')
            img_test_loader.append(DataLoader(test_dataset, batch_size=batch_size, shuffle=False))
            
        return img_test_loader
    
    else:   # external testing
        
        test_dataset = LoadGraphDataset(root='', raw_data_path='', out_dir=f'{out_dir}')
        img_test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return img_test_loader
        


def read_feat(df_info: pd.DataFrame, slides: list, patch_size: int, model: str, phenotype: str):
    
    df_info_sub = df_info[df_info['case_id'].isin(slides)]
    
    # features
    feat_path = [f'{model}_files_{patch_size}/{case_id}/features.pt' for case_id in df_info_sub.case_id]
    features = [torch.load(path, map_location=MAP_LOCATION, weights_only=False) for path in feat_path]

    # labels
    if phenotype=='dys':
        labels = list(df_info_sub.is_dysplasia)
    elif phenotype=='mole':
        labels = list(df_info_sub.is_proliferative)
    else:
        raise ValueError

    # case_ids
    case_ids = list(df_info_sub.case_id)
    
    return features, labels, case_ids



def get_coords(file_path, dtype=torch.float16):    # path of c_idx.txt
    
    df_patch = pd.read_csv(file_path, sep='\t', header=None)
    data = torch.tensor(df_patch.values, dtype=dtype)
    
    return data