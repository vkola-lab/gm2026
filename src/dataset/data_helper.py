import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset, SubsetRandomSampler, RandomSampler
from torch_geometric.loader import DataLoader
from torch_geometric.data import Dataset as PGDataset
from torch_geometric.data import Data as PGData
from torch_geometric.data import Batch
import numpy as np
import pandas as pd
import os
import glob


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
        gene_data = torch.unsqueeze(gene_data, 0)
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
    
    def __init__(self, root, raw_data_path, out_dir, save=True, transform=None, pre_transform=None, pre_filter=None):
        self.root = root
        self.raw_data_path = raw_data_path
        self.out_dir = out_dir
        # self.patch_size = patch_size
        # self.model = model
        self.save = save
        super(GraphDataset, self).__init__(root, transform, pre_transform, pre_filter)

    @property
    def raw_file_names(self):
        return self.raw_data_path

    @property
    def processed_file_names(self):
        return glob.glob(f'{self.out_dir}/*.pt')

    @property
    def data(self):
        return pd.read_csv(self.raw_data_path)

    def download(self):
        pass

    def process(self):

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

            if self.save:
                torch.save(data, f'{self.out_dir}/data_{index}.pt')


    def _get_node_features(self, feature_path):
        return torch.load(feature_path, weights_only=False, map_location="cpu")

    def _get_adjacency_info(self, adj_mat_path):
        obj = torch.load(adj_mat_path, weights_only=False, map_location="cpu")

        # dict with edge_index (default)
        if isinstance(obj, dict) and "edge_index" in obj:
            return obj["edge_index"].long()  # [2, E]

        # sparse COO adjacency
        if isinstance(obj, torch.Tensor) and obj.is_sparse:
            return obj.coalesce().indices().long()  # [2, E]

        # dense legacy (old - deprecated)
        if isinstance(obj, torch.Tensor):
            return (obj != 0).nonzero(as_tuple=False).T.long()  # [2, E]

        raise ValueError(f"Unsupported adjacency in {adj_mat_path}")

    def len(self):
        return self.data.shape[0]

    def get(self, idx):
        data = torch.load(f'{self.out_dir}/data_{idx}.pt', weights_only=False, map_location="cpu")
        return data


class LoadGraphDataset(PGDataset):
    
    def __init__(self, root, raw_data_path, out_dir, transform=None, pre_transform=None, pre_filter=None):
        self.root = root
        self.raw_data_path = raw_data_path
        self.out_dir = out_dir
        # self.ids = [str(x).strip() for x in pd.read_csv(raw_data_path)["case_id"].tolist()]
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
        data = torch.load(os.path.join(self.out_dir, f'data_{idx}.pt'), weights_only=False, map_location="cpu")
        return data



class PairedDataset(PGDataset):

    def __init__(self, root, gene_path=None, img_path=None, x_dim=1024, G=200, transform=None, pre_transform=None, pre_filter=None):
        self.root = root
        self.gene_path = gene_path             # gene matrix w/ label
        self.img_path = img_path               # img feature path w/ label
        self.x_dim = x_dim
        self.G = G
        super(PairedDataset, self).__init__(root, transform, pre_transform, pre_filter)
    
    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        if self.gene_path is not None:
            df_ge = pd.read_csv(self.gene_path, index_col=0)
            ge_ids = df_ge.columns.to_list()
        else:
            ge_ids = []
        if self.img_path is not None:
            df_img_path = pd.read_csv(self.img_path, index_col=0)
            img_ids = list(df_img_path.case_id.values)
        else:
            img_ids = []
        all_ids = sorted(list(set(ge_ids) | set(img_ids)))
        if len(all_ids) == 0:
            print('Gene path and image path cannot be None at the same time.')
        return [f"data_{i}.pt" for i in range(len(all_ids))]

    def process(self):
        
        os.makedirs(self.root, exist_ok=True)
        
        if self.gene_path is not None:
            df_ge = pd.read_csv(self.gene_path, index_col=0)
            ge_ids = df_ge.columns.to_list()
            self.G = df_ge.shape[0] - 1
        else:
            ge_ids = []
        if self.img_path is not None:
            df_img_path = pd.read_csv(self.img_path, index_col=0)
            img_ids = list(df_img_path.case_id.values)
        else:
            img_ids = []
        self.all_ids = sorted(list(set(ge_ids) | set(img_ids)))

        for index, case_id in enumerate(self.all_ids):
            if case_id in img_ids:
                row = df_img_path[df_img_path['case_id']==case_id].iloc[0]
                node_features = self._get_node_features(os.path.join(row['path'], 'features.pt'))
                edge_index = self._get_adjacency_info(os.path.join(row['path'], 'adj_s.pt'))
                coords = get_coords(os.path.join(row['path'], 'c_idx.txt'))
                label = torch.as_tensor(row['label'], dtype=torch.float32)

                if case_id in ge_ids:
                    ge_col = df_ge.loc[:,case_id].values
                    gene_features = torch.from_numpy(ge_col[:-1].astype('float32'))
                    gene_features = torch.unsqueeze(gene_features, 0)
                else:
                    gene_features = torch.zeros(1, self.G, dtype=torch.float32)

                data = PGData(x = node_features,
                              edge_index = edge_index,
                              coords = coords,
                              case_id = case_id,
                              gene_features = gene_features,
                              label = label
                )

            else:
                node_features = torch.empty((0, self.x_dim), dtype=torch.float32)
                edge_index = torch.empty((2, 0), dtype=torch.long)
                coords = torch.empty((0, 2), dtype=torch.long)

                ge_col = df_ge.loc[:,case_id].values
                gene_features = torch.from_numpy(ge_col[:-1].astype('float32'))
                gene_features = torch.unsqueeze(gene_features, 0)
                label = torch.as_tensor(ge_col[-1], dtype=torch.float32)

                data = PGData(x = node_features,
                              edge_index = edge_index,
                              coords = coords,
                              case_id = case_id,
                              gene_features = gene_features,
                              label = label
                )

            torch.save(data, f'{self.processed_dir}/data_{index}.pt')

    def _get_node_features(self, feature_path):
        return torch.load(feature_path, weights_only=False, map_location="cpu")

    def _get_adjacency_info(self, adj_mat_path):
        obj = torch.load(adj_mat_path, weights_only=False, map_location="cpu")

        # dict with edge_index (default)
        if isinstance(obj, dict) and "edge_index" in obj:
            return obj["edge_index"].long()  # [2, E]

        # sparse COO adjacency
        if isinstance(obj, torch.Tensor) and obj.is_sparse:
            return obj.coalesce().indices().long()  # [2, E]

        # dense legacy (old - deprecated)
        if isinstance(obj, torch.Tensor):
            return (obj != 0).nonzero(as_tuple=False).T.long()  # [2, E]

        raise ValueError(f"Unsupported adjacency in {adj_mat_path}")

    def len(self):
        # return len(self.all_ids)
        return len(self.processed_file_names)

    def get(self, idx):
        # data = torch.load(f'{self.out_dir}/data_{idx}.pt', weights_only=False, map_location="cpu")
        # return data
        path = os.path.join(self.processed_dir, f"data_{idx}.pt")
        return torch.load(path, weights_only=False, map_location="cpu")



#####################################
########## Data Functions ###########
#####################################


def load_paired_data(root, gene_dir, img_dir, n_fold=5, x_dim=1024, batch_size=4, train=True, external=False, decamp=False):

    if train:
        
        train_loader = []
        valid_loader = []
        
        for i in range(n_fold):
            
            train_root = f'{root}/train{i}'
            train_gene_path = f'{gene_dir}/train{i}.csv'
            train_img_path = f'{img_dir}/train{i}.csv'
            train_dataset = PairedDataset(train_root, train_gene_path, train_img_path, x_dim)
            train_loader.append(DataLoader(train_dataset, batch_size=batch_size, shuffle=True))
            
            valid_root = f'{root}/valid{i}'
            valid_gene_path = f'{gene_dir}/valid{i}.csv'
            valid_img_path = f'{img_dir}/valid{i}.csv'
            valid_dataset = PairedDataset(valid_root, valid_gene_path, valid_img_path, x_dim)
            valid_loader.append(DataLoader(valid_dataset, batch_size=batch_size, shuffle=False))
            
        return train_loader, valid_loader

    elif (not train) and (not external):    # internal testing
        
        test_loader = []
        
        for i in range(n_fold):
            test_root = f'{root}/test{i}'
            test_gene_path = f'{gene_dir}/test{i}.csv'
            test_img_path = f'{img_dir}/test{i}.csv'
            test_dataset = PairedDataset(test_root, test_gene_path, test_img_path, x_dim)
            test_loader.append(DataLoader(test_dataset, batch_size=batch_size, shuffle=False))
            
        return test_loader

    else:     # external testing
        
        ext_test_loader = []

        for i in range(n_fold):
            if decamp:
                ext_test_root = f'{root}/ext_test_decamp{i}'
            else:
                ext_test_root = f'{root}/ext_test_all{i}'
            if (gene_dir is not None) and (img_dir is not None):
                ext_test_gene_path = f'{gene_dir}/fold{i}.csv'
                ext_test_img_path = f'{img_dir}/external.csv'
                ext_test_dataset = PairedDataset(ext_test_root, ext_test_gene_path, ext_test_img_path, x_dim)
                ext_test_loader.append(DataLoader(ext_test_dataset, batch_size=batch_size, shuffle=False))
            elif (gene_dir is None) and (img_dir is not None):
                ext_test_img_path = f'{img_dir}/external.csv'
                ext_test_dataset = PairedDataset(ext_test_root, None, ext_test_img_path, x_dim)
                ext_test_loader.append(DataLoader(ext_test_dataset, batch_size=batch_size, shuffle=False))
            elif (gene_dir is not None) and (img_dir is None):
                ext_test_gene_path = f'{gene_dir}/fold{i}.csv'
                ext_test_dataset = PairedDataset(ext_test_root, ext_test_gene_path, None, x_dim)
                ext_test_loader.append(DataLoader(ext_test_dataset, batch_size=batch_size, shuffle=False))
        return ext_test_loader



def load_fusion_internal_testing(root, gene_dir, img_dir, n_fold=5, x_dim=1024, batch_size=4, wsi=True, ge=True):
    '''
    Only one of wsi and ge can be true.
    If both true, the dataset reduces to the internal testing set of model abcd's. => Use that instead
    '''

    if wsi and (not ge):    # WSI only
        
        test_loader = []
        
        for i in range(n_fold):
            test_root = f'{root}/test{i}/WSI'
            test_gene_path = None
            test_img_path = f'{img_dir}/test{i}.csv'
            test_dataset = PairedDataset(test_root, test_gene_path, test_img_path, x_dim)
            test_loader.append(DataLoader(test_dataset, batch_size=batch_size, shuffle=False))
            
        return test_loader

    elif (not wsi) and ge:   # GE only

        test_loader = []

        for i in range(n_fold):
            test_root = f'{root}/test{i}/GE'
            test_gene_path = f'{gene_dir}/test{i}.csv'
            test_img_path = None
            test_dataset = PairedDataset(test_root, test_gene_path, test_img_path, x_dim)
            test_loader.append(DataLoader(test_dataset, batch_size=batch_size, shuffle=False))

        return test_loader

    else:
        print('wsi and ge cannot be both True or both False.')



def read_gene(basedir, batch_size=8, n_fold=5, train=True, external=False):
    
    if train:
        
        gene_train_loader = []
        gene_valid_loader = []
        
        for i in range(n_fold):
            df_gene_train = pd.read_csv(f'{basedir}/train{i}.csv', index_col=0)
            df_gene_valid = pd.read_csv(f'{basedir}/valid{i}.csv', index_col=0)
            gene_train_loader.append(DataLoader(GeneDataset(df_gene_train), batch_size=batch_size, shuffle=True))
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
        


def read_image(graph=True, fmodel='uni', model='abcd', batch_size=8, n_fold=5, train=True, external=False):
    
    if graph:     # pyg dataset
        
        root = ''
        
        if train:
            
            img_train_loader = []
            img_valid_loader = []
        
            for i in range(n_fold):
                
                raw_data_path_train = f'../../preprocessing/WSI/img_data/{fmodel}/{model}/train{i}.csv'
                out_dir_train = f'../../preprocessing/WSI/img_data/GraphDataset/{fmodel}/{model}/train{i}'
                os.makedirs(out_dir_train, exist_ok=True)
                train_dataset = GraphDataset(root=root, raw_data_path=raw_data_path_train, out_dir=out_dir_train)                
                img_train_loader.append(DataLoader(train_dataset, batch_size=batch_size, shuffle=True))
                
                raw_data_path_valid = f'../../preprocessing/WSI/img_data/{fmodel}/{model}/valid{i}.csv'
                out_dir_valid = f'../../preprocessing/WSI/img_data/GraphDataset/{fmodel}/{model}/valid{i}'
                os.makedirs(out_dir_valid, exist_ok=True)
                valid_dataset = GraphDataset(root=root, raw_data_path=raw_data_path_valid, out_dir=out_dir_valid)
                img_valid_loader.append(DataLoader(valid_dataset, batch_size=batch_size, shuffle=False))
            
            return img_train_loader, img_valid_loader
        
        elif (not train) and (not external):
            
            img_test_loader = []
            
            for i in range(n_fold):
                
                raw_data_path_test = f'../../preprocessing/WSI/img_data/{fmodel}/{model}/test{i}.csv'
                out_dir_test = f'../../preprocessing/WSI/img_data/GraphDataset/{fmodel}/{model}/test{i}'
                os.makedirs(out_dir_test, exist_ok=True)
                test_dataset = GraphDataset(root=root, raw_data_path=raw_data_path_test, out_dir=out_dir_test)                
                img_test_loader.append(DataLoader(test_dataset, batch_size=batch_size, shuffle=False))
            
            return img_test_loader
        
        else:   # external testing
            
            raw_data_path_test = f'../../preprocessing/WSI/img_data/{fmodel}/external.csv'
            out_dir_test = f'../../preprocessing/WSI/GraphDataset/{fmodel}/external'
            os.makedirs(out_dir_test, exist_ok=True)
            test_dataset = GraphDataset(root=root, raw_data_path=raw_data_path_test, out_dir=out_dir_test)
            img_test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
            
            return img_test_loader
    
    else:     # torch dataset - not use
        pass



def load_image(out_dir, batch_size, n_fold=5, train=True, external=False):
    
    if train:
        
        img_train_loader = []
        img_valid_loader = []
        
        for i in range(n_fold):
            train_dataset = LoadGraphDataset(root='', raw_data_path='', out_dir=f'{out_dir}/train{i}')
            img_train_loader.append(DataLoader(train_dataset, batch_size=batch_size, shuffle=True))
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
    features = [torch.load(path, weights_only=False, map_location="cpu") for path in feat_path]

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


def _quick_align_check(gene_batch, img_batch):
    g_id = gene_batch['case_id']
    w_id = img_batch.case_id
    print(g_id)
    print(w_id)