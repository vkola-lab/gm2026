
rm(list=ls())

library(biomaRt)
ensembl<-useEnsembl(biomart="genes",dataset="hsapiens_gene_ensembl")

library(GeneOverlap)
library(GSVA)
library(GSEABase)
library(glue)
library(readxl)
library(openxlsx)


################################
##### Test1: PCA Dataset 1 #####
################################

gene.modules = readRDS('combined_gene_set.rds')   # benchmark

for (i in 1:5){
  
  gene.reg = readRDS(glue('dys_genes_{i}.rds'))
  gene.up = gene.reg[gene.reg$t>0,]
  gene.down = gene.reg[gene.reg$t<0,]
  gene.up = head(gene.up[order(gene.up$t,decreasing=TRUE),], 100)
  gene.down = head(gene.down[order(gene.down$t,decreasing=FALSE),], 100)
  gene.up = rownames(gene.up)
  gene.down = rownames(gene.down)
  
  print(glue('======= fold{i} ======='))
  
  for (col in names(gene.modules)){
    go.obj = newGeneOverlap(gene.modules[[col]], gene.up)
    go.obj = testGeneOverlap(go.obj)
    if (getPval(go.obj)<0.05){
      print(paste(col, 'up genes'))
      print(getOddsRatio(go.obj))
      print('')
    }
  }
  
  for (col in names(gene.modules)){
    go.obj = newGeneOverlap(gene.modules[[col]], gene.down)
    go.obj = testGeneOverlap(go.obj)
    if (getPval(go.obj)<0.05){
      print(paste(col, 'down genes'))
      print(getOddsRatio(go.obj))
      print('')
    }
  }
}


############################
##### Test2: GSE114489 #####
############################

gene.all = read_excel('MerrickD_Histology-PersistVsRegress_MeanHisto_AllGenes.xlsx')
colnames(gene.all) = as.character(unlist(gene.all[1, ]))
gene.all = gene.all[-1, ]

# progression/regression
gene.progression = gene.all[1:395,]
gene.progression.up = unique(gene.progression[gene.progression$`Relative Change`>0,]$RefSeq)    # 181
gene.progression.down = unique(gene.progression[gene.progression$`Relative Change`<0,]$RefSeq)  # 188

for (i in 1:5){
  
  gene.reg = readRDS(glue('dys_genes_{i}.rds'))
  gene.up = gene.reg[gene.reg$t>0,]
  gene.down = gene.reg[gene.reg$t<0,]
  gene.up = head(gene.up[order(gene.up$t,decreasing=TRUE),], 100)
  gene.down = head(gene.down[order(gene.down$t,decreasing=FALSE),], 100)
  gene.up = rownames(gene.up)
  gene.down = rownames(gene.down)
  gene.mapping.up = getBM(attributes=c("ensembl_gene_id","refseq_mrna"),
                          filters="ensembl_gene_id",mart=ensembl,values=gene.up)
  gene.up.refseq = gene.mapping.up$refseq_mrna
  gene.mapping.down = getBM(attributes=c("ensembl_gene_id","refseq_mrna"),
                          filters="ensembl_gene_id",mart=ensembl,values=gene.down)
  gene.down.refseq = gene.mapping.down$refseq_mrna
  
  print(glue('======= fold{i} ======='))
  
  go.obj = newGeneOverlap(gene.progression.up, gene.up.refseq)
  go.obj = testGeneOverlap(go.obj)
  if (getPval(go.obj)<0.05){
    print('up genes')
    print(getOddsRatio(go.obj))
  }
  
  go.obj = newGeneOverlap(gene.progression.down, gene.down.refseq)
  go.obj = testGeneOverlap(go.obj)
  if (getPval(go.obj)<0.05){
    print('down genes')
    print(getOddsRatio(go.obj))
  }
}

# histology
gene.all$`p-value (Pearson correlation)` = as.numeric(gene.all$`p-value (Pearson correlation)`)
gene.histology = gene.all[gene.all$`p-value (Pearson correlation)`<0.05,]
gene.histology.up = unique(gene.histology[gene.histology$`r-value`>0.5,]$RefSeq)       # 2999
gene.histology.down = unique(gene.histology[gene.histology$`r-value`<(-0.5),]$RefSeq)  # 593

for (i in 1:5){
  
  gene.reg = readRDS(glue('dys_genes_{i}.rds'))
  gene.up = gene.reg[gene.reg$t>0,]
  gene.down = gene.reg[gene.reg$t<0,]
  gene.up = head(gene.up[order(gene.up$t,decreasing=TRUE),], 100)
  gene.down = head(gene.down[order(gene.down$t,decreasing=FALSE),], 100)
  gene.up = rownames(gene.up)
  gene.down = rownames(gene.down)
  gene.mapping.up = getBM(attributes=c("ensembl_gene_id","refseq_mrna"),
                          filters="ensembl_gene_id",mart=ensembl,values=gene.up)
  gene.up.refseq = gene.mapping.up$refseq_mrna
  gene.mapping.down = getBM(attributes=c("ensembl_gene_id","refseq_mrna"),
                            filters="ensembl_gene_id",mart=ensembl,values=gene.down)
  gene.down.refseq = gene.mapping.down$refseq_mrna
  
  print(glue('======= fold{i} ======='))
  
  go.obj = newGeneOverlap(gene.histology.up, gene.up.refseq)
  go.obj = testGeneOverlap(go.obj)
  if (getPval(go.obj)<0.05){
    print('up genes')
    print(getOddsRatio(go.obj))
  }
  
  go.obj = newGeneOverlap(gene.histology.down, gene.down.refseq)
  go.obj = testGeneOverlap(go.obj)
  if (getPval(go.obj)<0.05){
    print('down genes')
    print(getOddsRatio(go.obj))
  }
}


