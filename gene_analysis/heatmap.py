import numpy as np
import pandas as pd
import rdata
from collections import Counter
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import colormaps
from PyComplexHeatmap import *

plt.rcParams['font.family'] = 'Arial'



# load annotations
dlist = ['PCA Dataset 1 Discovery', 'PCA Dataset 1 Validation', 'PCA Dataset 2', 'Colorado SPORE']

df_annot_pcga1_dis = pd.read_csv('../data/annotation/pcga1_dis.csv', index_col=0)
df_annot_pcga1_dis_gene = rdata.conversion.convert(rdata.parser.parse_file('../data/annotation/PCGA1_dis_gene.rds'))
df_annot_pcga1_dis_gene.index = df_annot_pcga1_dis_gene.index.str[:-9]
df_annot_pcga1_dis_gene = df_annot_pcga1_dis_gene.reset_index()
df_annot_pcga1_dis_gene.columns = ['case_id','smoking_status','batch','tin']
df_annot_pcga1_dis_all = pd.merge(df_annot_pcga1_dis, df_annot_pcga1_dis_gene, on='case_id', how='left')
df_annot_pcga1_dis_all['dataset'] = 0

df_annot_pcga1_val = pd.read_csv('../data/annotation/pcga1_val.csv', index_col=0)
df_annot_pcga1_val_gene = rdata.conversion.convert(rdata.parser.parse_file('../data/annotation/PCGA1_val_gene.rds'))
df_annot_pcga1_val_gene.index = df_annot_pcga1_val_gene.index.str[:-9]
df_annot_pcga1_val_gene = df_annot_pcga1_val_gene.reset_index()
df_annot_pcga1_val_gene.columns = ['case_id','smoking_status','batch','tin']
df_annot_pcga1_val_all = pd.merge(df_annot_pcga1_val, df_annot_pcga1_val_gene, on='case_id', how='left')
df_annot_pcga1_val_all['dataset'] = 1

df_annot_pcga2 = pd.read_csv('../data/annotation/pcga2.csv', index_col=0)
df_annot_pcga2_gene = rdata.conversion.convert(rdata.parser.parse_file('../data/annotation/PCGA2_gene.rds'))[['individual_id','smoking_status','tin']]
df_annot_pcga2_gene['smoking_status'] = df_annot_pcga2_gene['smoking_status'].map({0:'Former',1:'Current'})
df_annot_pcga2_gene.columns = ['case_id','smoking_status','tin']
df_annot_pcga2_all = pd.merge(df_annot_pcga2, df_annot_pcga2_gene, on='case_id', how='left')
df_annot_pcga2_all['dataset'] = 2

df_annot_gse114489 = pd.read_csv('../data/annotation/gse114489.csv', index_col=0)
df_annot_gse114489_gene = rdata.conversion.convert(rdata.parser.parse_file('../data/annotation/GSE114489_gene.rds'))
df_annot_gse114489_gene.set_index('ID', inplace=True)
df_annot_gse114489_gene = df_annot_gse114489_gene.reset_index('ID')
df_annot_gse114489_gene.columns = ['case_id','smoking_status']
df_annot_gse114489_gene['smoking_status'] = df_annot_gse114489_gene['smoking_status'].map({'F':'Former','C':'Current','N':'Current'})
df_annot_gse114489_all = pd.merge(df_annot_gse114489, df_annot_gse114489_gene, on='case_id', how='left')
df_annot_gse114489_all['dataset'] = 3


# get overlap genes
n_fold = 5
gene_train_list = []
annot_train_list = []

for i in range(n_fold):
    
    gene_train_fold = []
    annot_train_fold = []
    sample_train_fold = []
    
    gene_train = rdata.conversion.convert(rdata.parser.parse_file(f'../data/splits/pcga1_dis_train{i}.rds'))
    df_gene_train = pd.DataFrame(np.array(gene_train), index = list(np.array(gene_train.dim_0)), columns = list(np.array(gene_train.dim_1)))
    df_gene_train.columns = ['-'.join(c.split('-')[:-1]) for c in df_gene_train.columns]
    gene_train_fold.append(df_gene_train)
    df_annot = df_annot_pcga1_dis_all[['case_id', 'raw_grade', 'label', 'smoking_status', 'dataset']]
    df_annot.set_index('case_id', inplace=True)
    df_annot = df_annot.loc[list(df_gene_train.columns)]
    annot_train_fold.append(df_annot)
    sample_train_fold += list(df_gene_train.columns)
    
    gene_train = rdata.conversion.convert(rdata.parser.parse_file(f'../data/splits/pcga1_val_train{i}.rds'))
    df_gene_train = pd.DataFrame(np.array(gene_train), index = list(np.array(gene_train.dim_0)), columns = list(np.array(gene_train.dim_1)))
    df_gene_train.columns = ['-'.join(c.split('-')[:-1]) for c in df_gene_train.columns]
    gene_train_fold.append(df_gene_train)
    df_annot = df_annot_pcga1_val_all[['case_id', 'raw_grade', 'label', 'smoking_status', 'dataset']]
    df_annot.set_index('case_id', inplace=True)
    df_annot = df_annot.loc[list(df_gene_train.columns)]
    annot_train_fold.append(df_annot)
    sample_train_fold += list(df_gene_train.columns)
    
    gene_train = rdata.conversion.convert(rdata.parser.parse_file(f'../data/splits/pcga2_train{i}_all.rds'))
    df_gene_train = pd.DataFrame(np.array(gene_train), index = list(np.array(gene_train.dim_0)), columns = list(np.array(gene_train.dim_1)))
    df_gene_train_pcga2 = df_gene_train
    gene_train_fold.append(df_gene_train)
    df_annot = df_annot_pcga2_all[['case_id', 'raw_grade', 'label', 'smoking_status', 'dataset']]
    df_annot.set_index('case_id', inplace=True)
    df_annot = df_annot.loc[list(df_gene_train.columns)]
    annot_train_fold.append(df_annot)
    sample_train_fold += list(df_gene_train.columns)
    
    gene_train = rdata.conversion.convert(rdata.parser.parse_file(f'../data/splits/gse114489_train{i}.rds'))
    df_gene_train = pd.DataFrame(np.array(gene_train), index = list(np.array(gene_train.dim_0)), columns = list(np.array(gene_train.dim_1)))
    gene_train_fold.append(df_gene_train)
    df_annot = df_annot_gse114489_all[['case_id', 'raw_grade', 'label', 'smoking_status', 'dataset']]
    df_annot.set_index('case_id', inplace=True)
    df_annot = df_annot.loc[list(df_gene_train.columns)]
    annot_train_fold.append(df_annot)
    sample_train_fold += list(df_gene_train.columns)
    
    gene_train_list.append(gene_train_fold)
    annot_train_list.append(annot_train_fold)


# clean up raw grades
raw_grade_mapping = {
    
    'Normal': 'normal',
    'normal': 'normal',
    'Inflammation': 'normal',
    'Inflamation': 'normal',
    'Reactive Airway Disease': 'normal',
    'Benign respiratory mucosa': 'normal',
    'NAD': 'normal',
    
    'Hyperplasia': 'hyperplasia',
    'Basal Cell Hyperplasia': 'hyperplasia',
    'Focal basal cell hyperplasia': 'hyperplasia',
    'Goblet Cell Hyperplasia': 'hyperplasia',
    'Reserve cell hyperplasia': 'hyperplasia',
    
    'Metaplasia': 'metaplasia',
    'Squamous Metaplasia': 'metaplasia',
    'Early squamous metaplasia': 'metaplasia',
    
    'MildD': 'mild dysplasia',
    'Mild dysplasia': 'dysplasia',
    'Mild Dysplasia': 'dysplasia',
    
    'ModD': 'moderate dysplasia',
    'Moderate Dysplasia': 'dysplasia',
    
    'SevD': 'severe dysplasia',
    'Severe Dysplasia': 'severe dysplasia',
    
    'Dysplastic squamous epithelium': 'dysplasia',
    'Detached fragments of dysplastic squamous epithelium': 'dysplasia',
    
    'Carcinoma In Situ': 'CIS',
    'Carcinoma In Situ+': 'CIS',
    
    'Invasive Carcinoma': 'SCC',
    'Invasive Keratinizing Squamous Cell Carcinoma': 'SCC',
    'LUSC': 'SCC',
}

df_annot_fold_list = [pd.concat([annot_train_list[i][j] for j in range(4)]) for i in range(n_fold)]
df_annot_all = pd.concat(df_annot_fold_list).reset_index().drop_duplicates().sort_values(by=['case_id']).set_index('case_id')
df_annot_all['grade'] = df_annot_all['raw_grade'].replace(raw_grade_mapping)

df_gene_fold_list = [pd.concat([gene_train_list[i][j] for j in range(4)], axis=1) for i in range(n_fold)]
all_genes = list(set(df_gene_fold_list[0].index) | set(df_gene_fold_list[1].index) | set(df_gene_fold_list[2].index) | set(df_gene_fold_list[3].index) | set(df_gene_fold_list[4].index))
gene_counts = []
for i in range(n_fold):
    gene_counts += list(df_gene_fold_list[i].index)
gene_counts = Counter(gene_counts)
df_gene_fold_appearance = pd.DataFrame(gene_counts,index=['fold_count']).T

# check gene freqency across folds
# print(df_gene_fold_appearance.reset_index(names='gene').groupby('fold_count').count()/len(all_genes))


# heatmap
label_colors = {1:colormaps.get_cmap('tab20b')(np.linspace(0,1,20))[16],
                0:colormaps.get_cmap('tab20b')(np.linspace(0,1,20))[19]}
grade_colors = {'normal': colormaps.get_cmap('Paired')(np.linspace(0,1,12))[1],
                'hyperplasia': colormaps.get_cmap('Paired')(np.linspace(0,1,12))[3],
                'metaplasia': colormaps.get_cmap('tab20b')(np.linspace(0,1,20))[9],
                'mild dysplasia': colormaps.get_cmap('tab20c')(np.linspace(0,1,20))[6],
                'moderate dysplasia': colormaps.get_cmap('tab20c')(np.linspace(0,1,20))[5],
                'severe dysplasia': colormaps.get_cmap('tab20c')(np.linspace(0,1,20))[4],
                'dysplasia': colormaps.get_cmap('Paired')(np.linspace(0,1,12))[11],
                'CIS': colormaps.get_cmap('Paired')(np.linspace(0,1,12))[5],
                'SCC': '#770000'}
smoke_colors = {'Current': colormaps.get_cmap('tab20b')(np.linspace(0,1,20))[8],
                'Former': colormaps.get_cmap('tab20b')(np.linspace(0,1,20))[11]}
dataset_colors = {0:'#0000CC',
                  1:'#99CCFF',
                  2:'#660000',
                  3:'#FF99CC'}
count_colors = {1:colormaps.get_cmap('viridis')(np.linspace(0,1,10))[5],
                2:colormaps.get_cmap('viridis')(np.linspace(0,1,10))[4],
                3:colormaps.get_cmap('viridis')(np.linspace(0,1,10))[3],
                4:colormaps.get_cmap('viridis')(np.linspace(0,1,10))[2],
                5:colormaps.get_cmap('viridis')(np.linspace(0,1,10))[1]}
col_split_order = ['normal', 'hyperplasia', 'metaplasia',
                   'mild dysplasia', 'moderate dysplasia', 'severe dysplasia', 'dysplasia', 'CIS', 'SCC']
cols = [c for c in col_split_order if c in df_annot_all.grade.unique()]

for i in range(n_fold):
        
    print(f'========== Fold {i} ==========')
    df = pd.concat([annot_train_list[i][j] for j in range(4)])
    df['grade'] = df['raw_grade'].replace(raw_grade_mapping)
    cols = [c for c in col_split_order if c in df.grade.unique()]
    data = pd.concat([gene_train_list[i][j] for j in range(4)], axis=1)
    df_genes = df_gene_fold_appearance.loc[list(pd.concat([gene_train_list[i][j] for j in range(4)], axis=1).index),:]

    col_ha = HeatmapAnnotation(Dyplasia_or_worse=anno_simple(df.label, add_text=False, legend=True, colors=label_colors,
                                                           height=10, text_kws={'fontsize':'20','color':'white','fontweight':'bold'},
                                                           legend_kws={'labels':['Yes','No'], 'color_text':False, 
                                                           'fontsize':20, 'title_fontsize':20}),
                               Histology_grade=anno_simple(df.grade, add_text=False, legend=True, colors=grade_colors,
                                                           legend_kws={'labels':['Normal', 'Hyperplasia', 'Metaplasia',
                                                                                 'Mild Dys', 'Moderate Dys', 'Severe Dys',
                                                                                 'Dysplasia', 'CIS', 'SCC'],
                                                                   'color_text':False, 'fontsize':20, 'title_fontsize':20},
                                                           height=10, text_kws={'fontsize':'20','color':'black','fontweight':'bold'}),
                               Smoking_status=anno_simple(df.smoking_status, add_text=False, legend=True, colors=smoke_colors,
                                                          height=10, legend_kws={'color_text':False, 'fontsize':20, 'title_fontsize':20}),
                               Dataset=anno_simple(df.dataset, add_text=False, legend=True, colors=dataset_colors, height=10,
                                                   legend_kws={'labels':['PCA Dataset 1\nDiscovery',
                                                                         'PCA Dataset 1\nValidation',
                                                                         'PCA Dataset 2',
                                                                         'Colorado SPORE'],
                                                               'color_text':False, 'fontsize':20, 'title_fontsize':20}),
                               label_side='right', label_kws={'fontsize':'20', 'color':'black'}, verbose=0,
                               hgap=3, plot_legend=True)
    
    row_ha = HeatmapAnnotation(N_folds_where_gene_appears=anno_simple(df_genes, add_text=False, legend=True,
                                                       colors=count_colors, height=6,
                                                       legend_kws={'color_text':False, 'fontsize':20, 'title_fontsize':20}),
                                label_side='top', label_kws={'fontsize':'12', 'color':'white'}, verbose=0, axis=0,
                                hgap=1, plot_legend=True)
    
    plt.figure(figsize=(15,17))
    cm = ClusterMapPlotter(data=data,
                           top_annotation=col_ha, z_score=0, left_annotation=row_ha,
                           row_cluster=True, row_cluster_method='ward', col_cluster=True, col_cluster_method='ward',
                           col_dendrogram=True, row_dendrogram=True, show_rownames=False, show_colnames=False,
                           yticklabels_kws={'labelsize':20,'labelcolor':'black'},
                           cmap='RdBu', label='z-score', verbose=0,
                           rasterized=True, legend=True, legend_anchor='ax_heatmap', legend_width=5,
                           legend_kws={'vmin':-2.1,'vmax':2.1}, legend_gap=5, legend_hpad=5, legend_vpad=35,
                           row_split_gap=0, col_split_gap=1, linewidths=0, subplot_gap=3, vmin=-2.1, vmax=2.1, center=0)
    
    for cbar in cm.cbars:
        if isinstance(cbar, mpl.colorbar.Colorbar):
               cbar.ax.tick_params(labelsize=20)
               cbar.set_label('z-score', fontsize=20)
               cbar.mappable.set_clim(-2.1, 2.1) 
               cbar.ax.set_position([1.1, 0.039, 0.02, 0.186])
    
    plt.show()