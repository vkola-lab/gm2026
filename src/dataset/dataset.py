import pandas as pd
import numpy as np
import rdata
import os
from data_helper import *


# -------------------------
# Data prep: training, validation, and internal testing
# Organize data by train/valid/test by fold.
# - Convert .rds gene data by cohort to .csv by fold.
# - Put together .csv files for WSI feature paths and labels. Write WSI graph dataset to disk.
# - Note: samples are all sorted by ID. Gene and image data IDs are matched.
# Run the following scripts beforehand:
# - preprocessing/gene/regression1.R and regression2.R to generate .rds gene data by cohort.
# - preprocessing/WSI/tile_WSI.py, compute_mask.py, and extract_features.py to generate slide features, edge indices, and coordinates.
# -------------------------

n_fold = 5
df_splits_pcga1_dis = []       # PCA1 discovery cohort
df_splits_pcga1_val = []       # PCA1 validation cohort
df_splits_pcga2_wsi_ge = []    # PCA2 (samples with both WSI and GE)
df_splits_pcga2_all = []       # PCA2 (all samples)
df_splits_cis = []             # Pennycuick et al.
df_splits_gse = []             # Colorado SPORE

for i in range(n_fold):
    
    df_pcga1_dis = pd.read_csv(f'../../data/splits/PCA1/Discovery/splits_{i}.csv', index_col=0)
    df_pcga1_val = pd.read_csv(f'../../data/splits/PCA1/Validation/splits_{i}.csv', index_col=0)
    df_pcga2_wsi_ge = pd.read_csv(f'../../data/splits/PCA2/WSI_GE/splits_{i}.csv', index_col=0)
    df_pcga2_all = pd.read_csv(f'../../data/splits/PCA2/all/splits_{i}.csv', index_col=0)
    df_cis = pd.read_csv(f'../../data/splits/Pennycuick/splits_{i}.csv', index_col=0)
    df_gse = pd.read_csv(f'../../data/splits/Colorado/splits_{i}.csv', index_col=0)
    
    df_splits_pcga1_dis.append(df_pcga1_dis)
    df_splits_pcga1_val.append(df_pcga1_val)
    df_splits_pcga2_wsi_ge.append(df_pcga2_wsi_ge)
    df_splits_pcga2_all.append(df_pcga2_all)
    df_splits_cis.append(df_cis)
    df_splits_gse.append(df_gse)

df_annot_pcga1_dis = pd.read_csv('../../data/annotation/PCA1_dis.csv', index_col=0)
df_annot_pcga1_val = pd.read_csv('../../data/annotation/PCA1_val.csv', index_col=0)
df_annot_pcga2 = pd.read_csv('../../data/annotation/PCA2.csv', index_col=0)
df_annot_cis = pd.read_csv('../../data/annotation/Pennycuick.csv', index_col=0)
df_annot_gse = pd.read_csv('../../data/annotation/Colorado.csv', index_col=0)

def read_gene_rds(path):
    parsed = rdata.parser.parse_file(path)
    converted = rdata.conversion.convert(parsed)
    df = pd.DataFrame(np.array(converted), index = list(np.array(converted.dim_0)), columns = list(np.array(converted.dim_1)))
    df = df.reindex(sorted(df.columns), axis=1)
    return df


##### Gene: samples with both WSI and GE (for models abcd) #####

os.makedirs('../../preprocessing/gene/abcd/csv', exist_ok=True)

# train
for i in range(n_fold):
    
    gene_pcga1_dis = read_gene_rds(f'../../preprocessing/gene/abcd/PCA1_dis_train{i}.rds')
    gene_pcga1_dis.columns = gene_pcga1_dis.columns.str.slice(stop=-9)
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(gene_pcga1_dis.columns)].label.values)
    
    gene_pcga1_val = read_gene_rds(f'../../preprocessing/gene/abcd/PCA1_val_train{i}.rds')
    gene_pcga1_val.columns = gene_pcga1_val.columns.str.slice(stop=-9)
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(gene_pcga1_val.columns)].label.values)
    
    gene_pcga2 = read_gene_rds(f'../../preprocessing/gene/abcd/PCA2_train{i}.rds')
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(gene_pcga2.columns)].label.values)
    
    gene_fold = pd.concat([gene_pcga1_dis, gene_pcga1_val, gene_pcga2],axis=1)
    gene_fold.loc['label',:] = label_pcga1_dis+label_pcga1_val+label_pcga2
    gene_fold.to_csv(f'../../preprocessing/gene/abcd/csv/train{i}.csv')

# validation
for i in range(n_fold):
    
    gene_pcga1_dis = read_gene_rds(f'../../preprocessing/gene/abcd/PCA1_dis_valid{i}.rds')
    gene_pcga1_dis.columns = gene_pcga1_dis.columns.str.slice(stop=-9)
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(gene_pcga1_dis.columns)].label.values)
    
    gene_pcga1_val = read_gene_rds(f'../../preprocessing/gene/abcd/PCA1_val_valid{i}.rds')
    gene_pcga1_val.columns = gene_pcga1_val.columns.str.slice(stop=-9)
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(gene_pcga1_val.columns)].label.values)
    
    gene_pcga2 = read_gene_rds(f'../../preprocessing/gene/abcd/PCA2_valid{i}.rds')
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(gene_pcga2.columns)].label.values)

    gene_fold = pd.concat([gene_pcga1_dis, gene_pcga1_val, gene_pcga2],axis=1)
    gene_fold.loc['label',:] = label_pcga1_dis+label_pcga1_val+label_pcga2
    gene_fold.to_csv(f'../../preprocessing/gene/abcd/csv/valid{i}.csv')

# test
for i in range(n_fold):
    
    gene_pcga1_dis = read_gene_rds(f'../../preprocessing/gene/abcd/PCA1_dis_test{i}.rds')
    gene_pcga1_dis.columns = gene_pcga1_dis.columns.str.slice(stop=-9)
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(gene_pcga1_dis.columns)].label.values)
    
    gene_pcga1_val = read_gene_rds(f'../../preprocessing/gene/abcd/PCA1_val_test{i}.rds')
    gene_pcga1_val.columns = gene_pcga1_val.columns.str.slice(stop=-9)
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(gene_pcga1_val.columns)].label.values)
    
    gene_pcga2 = read_gene_rds(f'../../preprocessing/gene/abcd/PCA2_test{i}_WSI_GE.rds')
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(gene_pcga2.columns)].label.values)
    
    gene_fold = pd.concat([gene_pcga1_dis, gene_pcga1_val, gene_pcga2],axis=1)
    gene_fold.loc['label',:] = label_pcga1_dis+label_pcga1_val+label_pcga2
    gene_fold.to_csv(f'../../preprocessing/gene/abcd/csv/test{i}.csv')


##### Gene: all samples (for the flexible fusion model) #####

os.makedirs('../../preprocessing/gene/flexible_fusion/csv', exist_ok=True)

# train
for i in range(n_fold):
    
    gene_pcga1_dis = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/PCA1_dis_train{i}.rds')
    gene_pcga1_dis.columns = gene_pcga1_dis.columns.str.slice(stop=-9)
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(gene_pcga1_dis.columns)].label.values)
    
    gene_pcga1_val = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/PCA1_val_train{i}.rds')
    gene_pcga1_val.columns = gene_pcga1_val.columns.str.slice(stop=-9)
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(gene_pcga1_val.columns)].label.values)
    
    gene_pcga2 = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/PCA2_train{i}.rds')
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(gene_pcga2.columns)].label.values)

    gene_gse = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/Colorado_train{i}.rds')
    label_gse = list(df_annot_gse[df_annot_gse.case_id.isin(gene_gse.columns)].label.values)
    
    gene_fold = pd.concat([gene_pcga1_dis, gene_pcga1_val, gene_pcga2, gene_gse],axis=1)
    gene_fold.loc['label',:] = label_pcga1_dis+label_pcga1_val+label_pcga2+label_gse
    gene_fold.to_csv(f'../../preprocessing/gene/flexible_fusion/csv/train{i}.csv')

# validation
for i in range(n_fold):
    
    gene_pcga1_dis = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/PCA1_dis_valid{i}.rds')
    gene_pcga1_dis.columns = gene_pcga1_dis.columns.str.slice(stop=-9)
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(gene_pcga1_dis.columns)].label.values)
    
    gene_pcga1_val = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/PCA1_val_valid{i}.rds')
    gene_pcga1_val.columns = gene_pcga1_val.columns.str.slice(stop=-9)
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(gene_pcga1_val.columns)].label.values)
    
    gene_pcga2 = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/PCA2_valid{i}_all.rds')
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(gene_pcga2.columns)].label.values)

    gene_gse = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/Colorado_valid{i}.rds')
    label_gse = list(df_annot_gse[df_annot_gse.case_id.isin(gene_gse.columns)].label.values)

    gene_fold = pd.concat([gene_pcga1_dis, gene_pcga1_val, gene_pcga2, gene_gse],axis=1)
    gene_fold.loc['label',:] = label_pcga1_dis+label_pcga1_val+label_pcga2+label_gse
    gene_fold.to_csv(f'../../preprocessing/gene/flexible_fusion/csv/valid{i}.csv')

# test
for i in range(n_fold):
    
    gene_pcga1_dis = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/PCA1_dis_test{i}.rds')
    gene_pcga1_dis.columns = gene_pcga1_dis.columns.str.slice(stop=-9)
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(gene_pcga1_dis.columns)].label.values)
    
    gene_pcga1_val = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/PCA1_val_test{i}.rds')
    gene_pcga1_val.columns = gene_pcga1_val.columns.str.slice(stop=-9)
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(gene_pcga1_val.columns)].label.values)
    
    gene_pcga2 = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/PCA2_test{i}_all.rds')
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(gene_pcga2.columns)].label.values)

    gene_gse = read_gene_rds(f'../../preprocessing/gene/flexible_fusion/Colorado_test{i}.rds')
    label_gse = list(df_annot_gse[df_annot_gse.case_id.isin(gene_gse.columns)].label.values)
    
    gene_fold = pd.concat([gene_pcga1_dis, gene_pcga1_val, gene_pcga2, gene_gse],axis=1)
    gene_fold.loc['label',:] = label_pcga1_dis+label_pcga1_val+label_pcga2+label_gse
    gene_fold.to_csv(f'../../preprocessing/gene/flexible_fusion/csv/test{i}.csv')


##### WSI: samples with both WSI and GE (for models abcd) #####
# Note: replace the processed slides paths with your own

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
cuda_loc = 0
MAP_LOCATION = f'cuda:{cuda_loc}'
torch.cuda.set_device(cuda_loc)

batch_size = 1
model = 'uni'
os.makedirs(f'../../preprocessing/WSI/img_data/{model}/abcd', exist_ok=True)

# train
for i in range(n_fold):
    
    samples_pcga1_dis = list(df_splits_pcga1_dis[i].train.values)
    path_pcga1_dis = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_dis]
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(samples_pcga1_dis)].label.values)
    
    samples_pcga1_val = list(df_splits_pcga1_val[i].train.values)
    path_pcga1_val = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_val]
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(samples_pcga1_val)].label.values)
    
    samples_pcga2 = list(df_splits_pcga2_wsi_ge[i].train.values)
    path_pcga2 = [f'{model}_files_128_PCA2/{case_id}' for case_id in samples_pcga2]
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(samples_pcga2)].label.values)
    
    df_wsi_sample_info = pd.DataFrame({'case_id': samples_pcga1_dis+samples_pcga1_val+samples_pcga2,
                                       'path': path_pcga1_dis+path_pcga1_val+path_pcga2,
                                       'label': label_pcga1_dis+label_pcga1_val+label_pcga2})
    
    df_wsi_sample_info.to_csv(f'../../preprocessing/WSI/img_data/{model}/abcd/train{i}.csv')

# valid
for i in range(n_fold):
    
    samples_pcga1_dis = list(df_splits_pcga1_dis[i].val.dropna().values)
    path_pcga1_dis = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_dis]
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(samples_pcga1_dis)].label.values)
    
    samples_pcga1_val = list(df_splits_pcga1_val[i].val.dropna().values)
    path_pcga1_val = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_val]
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(samples_pcga1_val)].label.values)
    
    samples_pcga2 = list(df_splits_pcga2_wsi_ge[i].val.dropna().values)
    path_pcga2 = [f'{model}_files_128_PCA2/{case_id}' for case_id in samples_pcga2]
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(samples_pcga2)].label.values)
    
    df_wsi_sample_info = pd.DataFrame({'case_id': samples_pcga1_dis+samples_pcga1_val+samples_pcga2,
                                       'path': path_pcga1_dis+path_pcga1_val+path_pcga2,
                                       'label': label_pcga1_dis+label_pcga1_val+label_pcga2})
    
    df_wsi_sample_info.to_csv(f'../../preprocessing/WSI/img_data/{model}/abcd/valid{i}.csv')

# test
for i in range(n_fold):
    
    samples_pcga1_dis = list(df_splits_pcga1_dis[i].test.dropna().values)
    path_pcga1_dis = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_dis]
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(samples_pcga1_dis)].label.values)
    
    samples_pcga1_val = list(df_splits_pcga1_val[i].test.dropna().values)
    path_pcga1_val = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_val]
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(samples_pcga1_val)].label.values)
    
    samples_pcga2 = list(df_splits_pcga2_wsi_ge[i].test.dropna().values)
    path_pcga2 = [f'{model}_files_128_PCA2/{case_id}' for case_id in samples_pcga2]
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(samples_pcga2)].label.values)
    
    df_wsi_sample_info = pd.DataFrame({'case_id': samples_pcga1_dis+samples_pcga1_val+samples_pcga2,
                                       'path': path_pcga1_dis+path_pcga1_val+path_pcga2,
                                       'label': label_pcga1_dis+label_pcga1_val+label_pcga2})
    
    df_wsi_sample_info.to_csv(f'../../preprocessing/WSI/img_data/{model}/abcd/test{i}.csv')

# write WSI graph dataset to disk
_, _ = read_image(fmodel=model, model='abcd', batch_size=batch_size, train=True)    # train and valid
_ = read_image(fmodel=model, model='abcd', batch_size=batch_size, train=False)      # test


##### WSI: all samples (for the flexible fusion model) #####
# Note: replace the processed slides paths with your own

os.makedirs(f'../../preprocessing/WSI/img_data/{model}/flexible_fusion', exist_ok=True)

# train
for i in range(n_fold):
    
    samples_pcga1_dis = list(df_splits_pcga1_dis[i].train.values)
    path_pcga1_dis = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_dis]
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(samples_pcga1_dis)].label.values)
    
    samples_pcga1_val = list(df_splits_pcga1_val[i].train.values)
    path_pcga1_val = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_val]
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(samples_pcga1_val)].label.values)
    
    samples_pcga2 = list(df_splits_pcga2_all[i].train.values)
    samples_pcga2 = [case_id for case_id in samples_pcga2 if case_id in df_annot_pcga2[df_annot_pcga2.WSI==1].case_id.values]
    path_pcga2 = [f'{model}_files_128_PCA2/{case_id}' for case_id in samples_pcga2]
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(samples_pcga2)].label.values)

    samples_cis = list(df_splits_cis[i].train.values)
    path_cis = [f'{model}_files_128_Pennycuick/{case_id}' for case_id in samples_cis]
    label_cis = list(df_annot_cis[df_annot_cis.case_id.isin(samples_cis)].label.values)
    
    df_wsi_sample_info = pd.DataFrame({'case_id': samples_pcga1_dis+samples_pcga1_val+samples_pcga2+samples_cis,
                                       'path': path_pcga1_dis+path_pcga1_val+path_pcga2+path_cis,
                                       'label': label_pcga1_dis+label_pcga1_val+label_pcga2+label_cis})
    
    df_wsi_sample_info.to_csv(f'../../preprocessing/WSI/img_data/{model}/flexible_fusion/train{i}.csv')

# valid
for i in range(n_fold):
    
    samples_pcga1_dis = list(df_splits_pcga1_dis[i].val.dropna().values)
    path_pcga1_dis = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_dis]
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(samples_pcga1_dis)].label.values)
    
    samples_pcga1_val = list(df_splits_pcga1_val[i].val.dropna().values)
    path_pcga1_val = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_val]
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(samples_pcga1_val)].label.values)
    
    samples_pcga2 = list(df_splits_pcga2_all[i].val.dropna().values)
    samples_pcga2 = [case_id for case_id in samples_pcga2 if case_id in df_annot_pcga2[df_annot_pcga2.WSI==1].case_id.values]
    path_pcga2 = [f'{model}_files_128_PCA2/{case_id}' for case_id in samples_pcga2]
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(samples_pcga2)].label.values)

    samples_cis = list(df_splits_cis[i].val.dropna().values)
    path_cis = [f'{model}_files_128_Pennycuick/{case_id}' for case_id in samples_cis]
    label_cis = list(df_annot_cis[df_annot_cis.case_id.isin(samples_cis)].label.values)
    
    df_wsi_sample_info = pd.DataFrame({'case_id': samples_pcga1_dis+samples_pcga1_val+samples_pcga2+samples_cis,
                                       'path': path_pcga1_dis+path_pcga1_val+path_pcga2+path_cis,
                                       'label': label_pcga1_dis+label_pcga1_val+label_pcga2+label_cis})
    
    df_wsi_sample_info.to_csv(f'../../preprocessing/WSI/img_data/{model}/flexible_fusion/valid{i}.csv')

# test
for i in range(n_fold):
    
    samples_pcga1_dis = list(df_splits_pcga1_dis[i].test.dropna().values)
    path_pcga1_dis = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_dis]
    label_pcga1_dis = list(df_annot_pcga1_dis[df_annot_pcga1_dis.case_id.isin(samples_pcga1_dis)].label.values)
    
    samples_pcga1_val = list(df_splits_pcga1_val[i].test.dropna().values)
    path_pcga1_val = [f'{model}_files_128_PCA1/{case_id}' for case_id in samples_pcga1_val]
    label_pcga1_val = list(df_annot_pcga1_val[df_annot_pcga1_val.case_id.isin(samples_pcga1_val)].label.values)
    
    samples_pcga2 = list(df_splits_pcga2_all[i].test.dropna().values)
    samples_pcga2 = [case_id for case_id in samples_pcga2 if case_id in df_annot_pcga2[df_annot_pcga2.WSI==1].case_id.values]
    path_pcga2 = [f'{model}_files_128_PCA2/{case_id}' for case_id in samples_pcga2]
    label_pcga2 = list(df_annot_pcga2[df_annot_pcga2.case_id.isin(samples_pcga2)].label.values)

    samples_cis = list(df_splits_cis[i].test.dropna().values)
    path_cis = [f'{model}_files_128_Pennycuick/{case_id}' for case_id in samples_cis]
    label_cis = list(df_annot_cis[df_annot_cis.case_id.isin(samples_cis)].label.values)
    
    df_wsi_sample_info = pd.DataFrame({'case_id': samples_pcga1_dis+samples_pcga1_val+samples_pcga2+samples_cis,
                                       'path': path_pcga1_dis+path_pcga1_val+path_pcga2+path_cis,
                                       'label': label_pcga1_dis+label_pcga1_val+label_pcga2+label_cis})
    
    df_wsi_sample_info.to_csv(f'../../preprocessing/WSI/img_data/{model}/flexible_fusion/test{i}.csv')

# write WSI graph dataset to disk
_, _ = read_image(fmodel=model, model='flexible_fusion', batch_size=batch_size, train=True)    # train and valid
_ = read_image(fmodel=model, model='flexible_fusion', batch_size=batch_size, train=False)      # test



# -------------------------
# Data prep: external testing, biospy samples
# - Convert .rds gene data by cohort to .csv by fold.
# - Put together .csv files for WSI feature paths and labels. Write WSI graph dataset to disk.
# - Note: Please refer to the "Availability of data and materials" section for details about DECAMP-1 and Jules Bordet Institute data.
#         Replace the gene expression data paths with your own.
# -------------------------

df_annot_decamp = pd.read_csv('../../data/annotation/DECAMP.csv', index_col=0).dropna().reset_index(drop=True)
df_annot_gse = pd.read_csv('../../data/annotation/JB.csv', index_col=0)
df_gene_decamp = read_gene_rds('../../preprocessing/gene/external/DECAMP_geneExp.rds')[list(df_annot_decamp.case_id)]
df_gene_gse = read_gene_rds('../../preprocessing/gene/external/JB_geneExp.rds')
label_decamp = list(df_annot_decamp.label.values)
label_gse = list(df_annot_gse.label.values)


##### Gene: all samples, map to models abcd gene sets #####

os.makedirs('../../preprocessing/gene/external/abcd/csv', exist_ok=True)

gene_folds = []
for i in range(n_fold):
    gene_set = list(pd.read_csv(f'../../preprocessing/gene/abcd/csv/train{i}.csv', index_col=0).index)[:-1]
    gene_folds.append(gene_set)

decamp_missing_genes_list = []
gse_missing_genes_list = []

for i in range(n_fold):
    
    df_decamp_matched = df_gene_decamp.reindex(gene_folds[i])
    decamp_missing_genes = list(df_decamp_matched[df_decamp_matched.isna().any(axis=1)].index)
    decamp_missing_genes_list.append(decamp_missing_genes)
    df_decamp_matched = df_decamp_matched.fillna(df_decamp_matched.mean())
    
    df_gse_matched = df_gene_gse.reindex(gene_folds[i])
    gse_missing_genes = list(df_gse_matched[df_gse_matched.isna().any(axis=1)].index)
    gse_missing_genes_list.append(gse_missing_genes)
    df_gse_matched = df_gse_matched.fillna(df_gse_matched.mean())
    
    gene_fold = pd.concat([df_decamp_matched, df_gse_matched],axis=1)
    gene_fold.loc['label',:] = label_decamp+label_gse
    gene_fold.to_csv(f'../../preprocessing/gene/external/abcd/csv/fold{i}.csv')

# optional: check missing genes
# print(decamp_missing_genes_list)
# print(gse_missing_genes_list)


##### Gene: samples with both WSI and GE, map to models abcd gene sets #####

os.makedirs('../../preprocessing/gene/external/abcd/decamp/csv', exist_ok=True)

for i in range(n_fold):
    
    df_decamp_matched = df_gene_decamp.reindex(gene_folds[i])
    df_decamp_matched = df_decamp_matched.fillna(df_decamp_matched.mean())
    
    gene_fold = df_decamp_matched
    gene_fold.loc['label',:] = label_decamp
    gene_fold.to_csv(f'../../preprocessing/gene/external/abcd/decamp/csv/fold{i}.csv')


##### Gene: all samples, map to the flexible fusion model gene sets #####

os.makedirs('../../preprocessing/gene/external/flexible_fusion/csv', exist_ok=True)

gene_folds = []
for i in range(n_fold):
    gene_set = list(pd.read_csv(f'../../preprocessing/gene/flexible_fusion/csv/train{i}.csv', index_col=0).index)[:-1]
    gene_folds.append(gene_set)

decamp_missing_genes_list = []
gse_missing_genes_list = []

for i in range(n_fold):
    
    df_decamp_matched = df_gene_decamp.reindex(gene_folds[i])
    decamp_missing_genes = list(df_decamp_matched[df_decamp_matched.isna().any(axis=1)].index)
    decamp_missing_genes_list.append(decamp_missing_genes)
    df_decamp_matched = df_decamp_matched.fillna(df_decamp_matched.mean())
    
    df_gse_matched = df_gene_gse.reindex(gene_folds[i])
    gse_missing_genes = list(df_gse_matched[df_gse_matched.isna().any(axis=1)].index)
    gse_missing_genes_list.append(gse_missing_genes)
    df_gse_matched = df_gse_matched.fillna(df_gse_matched.mean())
    
    gene_fold = pd.concat([df_decamp_matched, df_gse_matched],axis=1)
    gene_fold.loc['label',:] = label_decamp+label_gse
    gene_fold.to_csv(f'../../preprocessing/gene/external/flexible_fusion/csv/fold{i}.csv')

# optional: check missing genes
# print(decamp_missing_genes_list)
# print(gse_missing_genes_list)

# gene expression data without filling nan's -> for gene heatmaps
for i in range(n_fold):
    
    df_decamp_matched = df_gene_decamp.reindex(gene_folds[i])
    decamp_missing_genes = list(df_decamp_matched[df_decamp_matched.isna().any(axis=1)].index)
    
    df_gse_matched = df_gene_gse.reindex(gene_folds[i])
    gse_missing_genes = list(df_gse_matched[df_gse_matched.isna().any(axis=1)].index)
    
    gene_fold = pd.concat([df_decamp_matched, df_gse_matched],axis=1)
    gene_fold.loc['label',:] = label_decamp+label_gse
    gene_fold.to_csv(f'../../preprocessing/gene/external/flexible_fusion/csv/fold{i}_nofill.csv')


##### Gene: samples with both WSI and GE, map to the flexible fusion model gene sets #####

os.makedirs('../../preprocessing/gene/external/flexible_fusion/decamp/csv', exist_ok=True)

for i in range(n_fold):
    
    df_decamp_matched = df_gene_decamp.reindex(gene_folds[i])
    df_decamp_matched = df_decamp_matched.fillna(df_decamp_matched.mean())
    
    gene_fold = df_decamp_matched
    gene_fold.loc['label',:] = label_decamp
    gene_fold.to_csv(f'../../preprocessing/gene/external/flexible_fusion/decamp/csv/fold{i}.csv')


##### WSI: DECAMP only #####
# Note: replace the processed slides paths with your own

os.makedirs(f'../../preprocessing/WSI/img_data/{model}/external', exist_ok=True)

samples_decamp = list(df_annot_decamp.case_id.values)
path_decamp = [f'{model}_files_128_DECAMP/{case_id}' for case_id in samples_decamp]
label_decamp = list(df_annot_decamp.label.values)

df_wsi_sample_info = pd.DataFrame({'case_id': samples_decamp,
                                    'path': path_decamp,
                                    'label': label_decamp})

df_wsi_sample_info.to_csv(f'../../preprocessing/WSI/img_data/{model}/external/external.csv')

# write WSI graph dataset to disk
_ = read_image(fmodel=model, batch_size=batch_size, train=False, external=True)



# -------------------------
# Data prep: external testing, brushing samples
# - Convert .rds gene data by cohort to .csv by fold.
# - Note: Please refer to the "Availability of data and materials" section for details about PCA brushing data.
#         Replace the gene expression data paths with your own.
# -------------------------

df_annot_pcga1_dis = pd.read_csv('../../data/annotation/PCA1_brush_dis.csv', index_col=0)
df_annot_pcga1_val = pd.read_csv('../../data/annotation/PCA1_brush_val.csv', index_col=0)
df_annot_pcga2 = pd.read_csv('../../data/annotation/PCA2_brush.csv', index_col=0)
df_annot_pcga2['patient_id'] = df_annot_pcga2['case_id'].str[:-8]

df_gene_pcga1_dis = read_gene_rds('../../preprocessing/gene/external_brush/PCA1_dis_brush.rds')
df_gene_pcga1_dis.columns = list(df_annot_pcga1_dis.case_id)
df_gene_pcga1_val = read_gene_rds('../../preprocessing/gene/external_brush/PCA1_val_brush.rds')
df_gene_pcga1_val.columns = list(df_annot_pcga1_val.case_id)
df_gene_pcga2 = read_gene_rds('../../preprocessing/gene/external_brush/PCA2_brush.rds')
df_gene_pcga2 = df_gene_pcga2[list(df_annot_pcga2.case_id)]

label_pcga1_dis = list(df_annot_pcga1_dis.label.values)
label_pcga1_val = list(df_annot_pcga1_val.label.values)
label_pcga2 = list(df_annot_pcga2.label.values)


##### Gene: all samples, map to models abcd #####

os.makedirs('../../preprocessing/gene/external_brush/abcd/csv', exist_ok=True)

gene_folds = []
for i in range(n_fold):
    gene_set = list(pd.read_csv(f'../../preprocessing/gene/abcd/csv/train{i}.csv', index_col=0).index)[:-1]
    gene_folds.append(gene_set)

pcga1_dis_missing_genes_list = []
pcga1_val_missing_genes_list = []
pcga2_missing_genes_list = []

for i in range(n_fold):
    
    df_pcga1_dis_matched = df_gene_pcga1_dis.reindex(gene_folds[i])
    pcga1_dis_missing_genes = list(df_pcga1_dis_matched[df_pcga1_dis_matched.isna().any(axis=1)].index)
    pcga1_dis_missing_genes_list.append(pcga1_dis_missing_genes)
    df_pcga1_dis_matched = df_pcga1_dis_matched.fillna(df_pcga1_dis_matched.mean())
    
    df_pcga1_val_matched = df_gene_pcga1_val.reindex(gene_folds[i])
    pcga1_val_missing_genes = list(df_pcga1_val_matched[df_pcga1_val_matched.isna().any(axis=1)].index)
    pcga1_val_missing_genes_list.append(pcga1_val_missing_genes)
    df_pcga1_val_matched = df_pcga1_val_matched.fillna(df_pcga1_val_matched.mean())
    
    df_pcga2_matched = df_gene_pcga2.reindex(gene_folds[i])
    pcga2_missing_genes = list(df_pcga2_matched[df_pcga2_matched.isna().any(axis=1)].index)
    pcga2_missing_genes_list.append(pcga2_missing_genes)
    df_pcga2_matched = df_pcga2_matched.fillna(df_pcga2_matched.mean())
    
    gene_fold = pd.concat([df_pcga1_dis_matched, df_pcga1_val_matched, df_pcga2_matched],axis=1)
    gene_fold.loc['label',:] = label_pcga1_dis+label_pcga1_val+label_pcga2
    gene_fold.to_csv(f'../../preprocessing/gene/external_brush/abcd/csv/fold{i}.csv')

# optional: check missing genes
# print(pcga1_dis_missing_genes_list)
# print(pcga1_val_missing_genes_list)
# print(pcga2_missing_genes_list)


##### Gene: all samples, map to the flexible fusion model gene sets #####

os.makedirs('../../preprocessing/gene/external_brush/flexible_fusion/csv', exist_ok=True)

gene_folds = []
for i in range(n_fold):
    gene_set = list(pd.read_csv(f'../../preprocessing/gene/flexible_fusion/csv/train{i}.csv', index_col=0).index)[:-1]
    gene_folds.append(gene_set)

pcga1_dis_missing_genes_list = []
pcga1_val_missing_genes_list = []
pcga2_missing_genes_list = []

for i in range(n_fold):
    
    df_pcga1_dis_matched = df_gene_pcga1_dis.reindex(gene_folds[i])
    pcga1_dis_missing_genes = list(df_pcga1_dis_matched[df_pcga1_dis_matched.isna().any(axis=1)].index)
    pcga1_dis_missing_genes_list.append(pcga1_dis_missing_genes)
    df_pcga1_dis_matched = df_pcga1_dis_matched.fillna(df_pcga1_dis_matched.mean())
    
    df_pcga1_val_matched = df_gene_pcga1_val.reindex(gene_folds[i])
    pcga1_val_missing_genes = list(df_pcga1_val_matched[df_pcga1_val_matched.isna().any(axis=1)].index)
    pcga1_val_missing_genes_list.append(pcga1_val_missing_genes)
    df_pcga1_val_matched = df_pcga1_val_matched.fillna(df_pcga1_val_matched.mean())
    
    df_pcga2_matched = df_gene_pcga2.reindex(gene_folds[i])
    pcga2_missing_genes = list(df_pcga2_matched[df_pcga2_matched.isna().any(axis=1)].index)
    pcga2_missing_genes_list.append(pcga2_missing_genes)
    df_pcga2_matched = df_pcga2_matched.fillna(df_pcga2_matched.mean())
    
    gene_fold = pd.concat([df_pcga1_dis_matched, df_pcga1_val_matched, df_pcga2_matched],axis=1)
    gene_fold.loc['label',:] = label_pcga1_dis+label_pcga1_val+label_pcga2
    gene_fold.to_csv(f'../../preprocessing/gene/external_brush/flexible_fusion/csv/fold{i}.csv')

# optional: check missing genes
# print(pcga1_dis_missing_genes_list)
# print(pcga1_val_missing_genes_list)
# print(pcga2_missing_genes_list)