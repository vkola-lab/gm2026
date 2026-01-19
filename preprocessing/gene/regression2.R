# =============================================================================
# File: regression2.R
# Purpose:
#   Select top up- and down- regulated genes for the flexible fusion model.
# Inputs:
#   - Gene expression data by cohort
#   - Gene annotations by cohort
#   - Data splits by cohort
# Outputs:
#   - reg_genes_flexible_fusion/dys_genes_*.rds
#   - reg_genes_flexible_fusion/dys_resid_*.rds
#   - flexible_fusion/<cohort>_<train/valid/test>*.rds
# =============================================================================


library(edgeR)
library(limma)
library(GSVA)
library(SummarizedExperiment)
library(sva)
library(glue)


#####################################
##### load gene expression data #####
#####################################

# Note: gene data were obtained from corresponding papers.
# Please refer to the "Availability of data and materials" section for more info.

# PCA Dataset 1
pcga1.dis <- readRDS(file="datadge_bx.rds")
pcga1.val <- readRDS(file="datadge_bx_Aim2.rds")

# PCA Dataset 2
pcga2 <- readRDS(file="PCGA2_datadge_bx.rds")
rownames(pcga2) <- gsub("\\.\\d+$", "", rownames(pcga2))
annot <- read.csv("../PCGA/pcga2_rna_seq.csv")
annot <- annot[, c(2,4)]
names(annot) <- c('individual_id','grade')
ids <- intersect(colnames(pcga2$counts),annot$individual_id)
pcga2 <- pcga2[,ids]

# Colorado SPORE
annot <- readRDS(file="GSE114489_ExpressionSet.rds")
annot <- annot[,pData(annot)$ffpeDX!="ND"]
gse <- exprs(annot)
rownames(gse) <- sub("_at$", "", rownames(gse))
colnames(gse) <- sub("\\_.*", "", colnames(gse))



#######################################
##### load gene sample annotation #####
#######################################

# PCA Dataset 1
pcga1.dis.annot <- readRDS(file="reg_annot/PCA1_discovery.rds")
pcga1.val.annot <- readRDS(file="reg_annot/PCA1_validation.rds")

# PCA Dataset 2
pcga2.annot <- readRDS(file="reg_annot/PCA2.rds")

# Colorado SPORE
gse.annot <- readRDS(file="reg_annot/Colorado.rds")


# histology grade to binary label
pcga1.hist.cont<-function(names){
  new.names<-as.character(names)
  new.names[grep("Normal",names)]<-"0"
  new.names[grep("Hyperplasia",names)]<-"0"
  new.names[grep("Metaplasia",names)]<-"0"
  new.names[grep("MildD",names)]<-"1"
  new.names[grep("ModD",names)]<-"1"
  new.names[grep("SevD",names)]<-"1"
  new.names[grep("UNK",names)]<-"2"
  return(as.numeric(new.names))
}

pcga2.hist.cont<-function(names){
  new.names<-as.character(names)
  new.names[grep("Normal",names)]<-"0"
  new.names[grep("NAD",names)]<-"0"
  new.names[grep("Inflammation",names)]<-"0"
  new.names[grep("Inflamation",names)]<-"0"
  new.names[grep("Reactive Airway Disease",names)]<-"0"
  new.names[grep("Basal Cell Hyperplasia",names)]<-"0"
  new.names[grep("Metaplasia",names)]<-"0"
  new.names[grep("Early squamous metaplasia",names)]<-"0"
  new.names[grep("Squamous Metaplasia",names)]<-"0"
  new.names[grep("Mild Dysplasia",names)]<-"1"
  new.names[grep("Mild dysplasia",names)]<-"1"
  new.names[grep("Moderate Dysplasia",names)]<-"1"
  new.names[grep("Severe Dysplasia",names)]<-"1"
  new.names[grep("Angiogenic Squamous Dysplasia",names)]<-"1"
  new.names[grep("Carcinoma In Situ",names)]<-"1"
  new.names[grep("Carcinoma In Situ+",names)]<-"1"
  new.names[grep("Invasive Carcinoma",names)]<-"1"
  return(as.numeric(new.names))
}

gse.hist.cont<-function(names){
  new.names<-as.character(names)
  new.names[grep("1",names)]<-"0"
  new.names[grep("2",names)]<-"0"
  new.names[grep("4",names)]<-"1"
  new.names[grep("5",names)]<-"1"
  new.names[grep("5.1",names)]<-"1"
  new.names[grep("6",names)]<-"1"
  new.names[grep("7",names)]<-"1"
  return(as.numeric(new.names))
}



############################
##### load data splits #####
############################

# PCA Dataset 1
pcga1.dis$samples <- cbind(PCGAID = substr(rownames(pcga1.dis$samples), 1, 30), pcga1.dis$samples)
pcga1.dis.splits <- list()
pcga1.dis.train.inds <- list()
pcga1.dis.valid.inds <- list()
pcga1.dis.test.inds <- list()
for (i in 1:5){
  s <- read.csv(glue("../../data/splits/PCA1/Discovery/splits_{i}.csv"))
  pcga1.dis.splits[[i]] <- s
  pcga1.dis.train.inds[[i]] <- which(pcga1.dis$samples$PCGAID %in% s$train)
  pcga1.dis.valid.inds[[i]] <- which(pcga1.dis$samples$PCGAID %in% s$val)
  pcga1.dis.test.inds[[i]] <- which(pcga1.dis$samples$PCGAID %in% s$test)
}

pcga1.val$samples <- cbind(PCGAID = substr(rownames(pcga1.val$samples), 1, 30), pcga1.val$samples)
pcga1.val.splits <- list()
pcga1.val.train.inds <- list()
pcga1.val.valid.inds <- list()
pcga1.val.test.inds <- list()
for (i in 1:5){
  s <- read.csv(glue("../../data/splits/PCA1/Validation/splits_{i}.csv"))
  pcga1.val.splits[[i]] <- s
  pcga1.val.train.inds[[i]] <- which(pcga1.val$samples$PCGAID %in% s$train)
  pcga1.val.valid.inds[[i]] <- which(pcga1.val$samples$PCGAID %in% s$val)
  pcga1.val.test.inds[[i]] <- which(pcga1.val$samples$PCGAID %in% s$test)
}

# PCA Dataset 2
pcga2.splits <- list()
pcga2.train.inds <- list()
pcga2.valid.inds <- list()
pcga2.test.inds <- list()
for (i in 1:5){
  s <- read.csv(glue("../../data/splits/PCA2/all/splits_{i}.csv"))
  pcga2.splits[[i]] <- s
  pcga2.train.inds[[i]] <- which(colnames(pcga2) %in% s$train)
  pcga2.valid.inds[[i]] <- which(colnames(pcga2) %in% s$val)
  pcga2.test.inds[[i]] <- which(colnames(pcga2) %in% s$test)
}

# Colorado SPORE
gse.splits <- list()
gse.train.inds <- list()
gse.valid.inds <- list()
gse.test.inds <- list()
for (i in 1:5){
  s <- read.csv(glue("../../data/splits/Colorado/splits_{i}.csv"))
  gse.splits[[i]] <- s
  gse.train.inds[[i]] <- which(colnames(gse) %in% s$train)
  gse.valid.inds[[i]] <- which(colnames(gse) %in% s$val)
  gse.test.inds[[i]] <- which(colnames(gse) %in% s$test)
}



#########################
##### Normalization #####
#########################

# PCA Dataset 1
pcga1.dis <- calcNormFactors(DGEList(counts=pcga1.dis),method="TMM")
pcga1.val <- calcNormFactors(DGEList(counts=pcga1.val),method="TMM")

# PCA Dataset 2
pcga2 <- calcNormFactors(DGEList(counts=pcga2),method="TMM")

# Colorado SPORE (microarray - no normalization)



###########################################
##### Intersection & batch correction #####
###########################################

genes_common <- Reduce(intersect,list(rownames(pcga1.dis$counts),rownames(pcga1.val$counts),rownames(pcga2),rownames(gse)))
pcga1.dis <- pcga1.dis[genes_common,]
pcga1.val <- pcga1.val[genes_common,]
pcga2 <- pcga2[genes_common,]
gse <- gse[genes_common,]

pc <- 0.5

# PCA Dataset 1
Combined_matrix <- cbind(cpm(pcga1.dis,log=TRUE,prior.count=pc), cpm(pcga1.val,log=TRUE,prior.count=pc))
Batch <- c(rep(1,ncol(pcga1.dis)),rep(2,ncol(pcga1.val)))
Adjusted_Combined_matrix <- ComBat(dat=Combined_matrix,batch=Batch,ref.batch=1)
Train.data.ind <- which(Batch==1)
Test.data.ind <- which(Batch==2)
pcga1.dis.logcpm <- Adjusted_Combined_matrix[,Train.data.ind]
pcga1.val.logcpm <- Adjusted_Combined_matrix[,Test.data.ind]

# PCA Dataset 2
Combined_matrix <- cbind(cpm(pcga1.dis,log=TRUE,prior.count=pc), cpm(pcga2,log=TRUE,prior.count=pc))
Batch <- c(rep(1,ncol(pcga1.dis)),rep(2,ncol(pcga2)))
Adjusted_Combined_matrix <- ComBat(dat=Combined_matrix,batch=Batch,ref.batch=1)
Test.data.ind <- which(Batch==2)
pcga2.logcpm <- Adjusted_Combined_matrix[,Test.data.ind]

# Colorado SPORE
Combined_matrix <- cbind(cpm(pcga1.dis,log=TRUE,prior.count=pc), gse)
Batch <- c(rep(1,ncol(pcga1.dis)),rep(2,ncol(gse)))
Adjusted_Combined_matrix <- ComBat(dat=Combined_matrix,batch=Batch,ref.batch=1)
Test.data.ind <- which(Batch==2)
gse <- Adjusted_Combined_matrix[,Test.data.ind]



######################
##### Regression #####
######################

# add dataset indicator
pcga1.dis.annot$dataset <- 1
pcga1.val.annot$dataset <- 2
pcga2.annot$dataset <- 3
gse.annot$dataset <- 4

all_levels <- c(1,2,3,4)

pcga1.dis.annot$dataset <- factor(pcga1.dis.annot$dataset, levels=all_levels)
pcga1.val.annot$dataset <- factor(pcga1.val.annot$dataset, levels=all_levels)
pcga2.annot$dataset <- factor(pcga2.annot$dataset, levels=all_levels)
gse.annot$dataset <- factor(gse.annot$dataset, levels=all_levels)

# manage patient IDs
pcga1.dis.annot$Patient <- paste0('PCGA01_', pcga1.dis.annot$Patient)
pcga1.val.annot$Patient <- paste0('PCGA01_', pcga1.val.annot$Patient)
gse.annot$subject_id <- paste0('GSE114489_', gse.annot$subject_id)

for (i in 1:5){
  
  pcga1.dis.ind <- pcga1.dis.train.inds[[i]]
  pcga1.val.ind <- pcga1.val.train.inds[[i]]
  pcga2.ind <- pcga2.train.inds[[i]]
  gse.ind <- gse.train.inds[[i]]
  
  print(glue("Calculating fold {i-1}..."))
  
  pcga1.dis.design.bx <- model.matrix(~as.factor(pcga1.hist.cont(pcga1.dis.annot$Dysplasia_Grade)[pcga1.dis.ind])+as.factor(as.character(pcga1.dis.annot$Genomic_Smoking_Status[pcga1.dis.ind]))+as.factor(pcga1.dis.annot$dataset[pcga1.dis.ind]))
  pcga1.val.design.bx <- model.matrix(~as.factor(pcga1.hist.cont(pcga1.val.annot$Dysplasia_Grade)[pcga1.val.ind])+as.factor(as.character(pcga1.val.annot$Genomic_Smoking_Status[pcga1.val.ind]))+as.factor(pcga1.val.annot$dataset[pcga1.val.ind]))
  pcga2.design.bx <- model.matrix(~as.factor(pcga2.hist.cont(pcga2.annot$grade)[pcga2.ind])+as.factor(as.character(pcga2.annot$smoking_status[pcga2.ind]))+as.factor(pcga2.annot$dataset[pcga2.ind]))
  gse.design.bx <- model.matrix(~as.factor(gse.hist.cont(gse.annot$ffpeDX)[gse.ind])+as.factor(as.character(gse.annot$smoke.stat[gse.ind]))+as.factor(gse.annot$dataset[gse.ind]))
  design.bx <- rbind(pcga1.dis.design.bx, pcga1.val.design.bx, pcga2.design.bx, gse.design.bx)
  combined_data <- cbind(pcga1.dis.logcpm[,pcga1.dis.ind],
                         pcga1.val.logcpm[,pcga1.val.ind],
                         pcga2.logcpm[,pcga2.ind], gse[,gse.ind])
  
  all_patient_ids <- c(pcga1.dis.annot$Patient[pcga1.dis.ind],
                      pcga1.val.annot$Patient[pcga1.val.ind],
                      pcga2.annot$patient_id[pcga2.ind],
                      gse.annot$subject_id[gse.ind])
  pat.block.bx <- as.factor(as.character(all_patient_ids))
  dupcor.bx <- duplicateCorrelation(combined_data,design.bx,block=pat.block.bx)
  
  fit.bx <- lmFit(combined_data,design.bx,block=pat.block.bx,correlation=dupcor.bx$consensus.correlation)
  fit.bx <- eBayes(fit.bx)
  res.bx <- topTable(fit.bx,coef=2,adjust.method="fdr",n=nrow(combined_data))

  reg_output <- "reg_genes_flexible_fusion"
  dir.create(reg_output, recursive=TRUE, showWarnings=FALSE)
  saveRDS(res.bx, file.path(reg_output, glue("dys_genes_{i-1}.rds")))
}

# get residuals
for (i in 1:5){
  
  pcga1.dis.ind <- pcga1.dis.train.inds[[i]]
  pcga1.val.ind <- pcga1.val.train.inds[[i]]
  pcga2.ind <- pcga2.train.inds[[i]]
  gse.ind <- gse.train.inds[[i]]
  
  print(glue("Calculating fold {i-1}..."))
  
  pcga1.dis.design.res <- model.matrix(~as.factor(as.character(pcga1.dis.annot$Genomic_Smoking_Status[pcga1.dis.ind]))+as.factor(pcga1.dis.annot$dataset[pcga1.dis.ind]))
  pcga1.val.design.res <- model.matrix(~as.factor(as.character(pcga1.val.annot$Genomic_Smoking_Status[pcga1.val.ind]))+as.factor(pcga1.val.annot$dataset[pcga1.val.ind]))
  pcga2.design.res <- model.matrix(~as.factor(as.character(pcga2.annot$smoking_status[pcga2.ind]))+as.factor(pcga2.annot$dataset[pcga2.ind]))
  gse.design.res <- model.matrix(~as.factor(as.character(gse.annot$smoke.stat[gse.ind]))+as.factor(gse.annot$dataset[gse.ind]))
  design.res <- rbind(pcga1.dis.design.res, pcga1.val.design.res, pcga2.design.res, gse.design.res)
  combined_data <- cbind(pcga1.dis.logcpm[,pcga1.dis.ind],
                         pcga1.val.logcpm[,pcga1.val.ind],
                         pcga2.logcpm[,pcga2.ind], gse[,gse.ind])
  
  all_patient_ids <- c(pcga1.dis.annot$Patient[pcga1.dis.ind],
                      pcga1.val.annot$Patient[pcga1.val.ind],
                      pcga2.annot$patient_id[pcga2.ind],
                      gse.annot$subject_id[gse.ind])
  pat.block.res <- as.factor(as.character(all_patient_ids))
  dupcor.res <- duplicateCorrelation(combined_data,design.res,block=pat.block.res)
  
  fit.res <- lmFit(combined_data,design.res,block=pat.block.res,correlation=dupcor.res$consensus.correlation)
  fit.res <- eBayes(fit.res)
  resid.matrix<-residuals(fit.res, combined_data)
  
  saveRDS(resid.matrix, file.path(reg_output, glue("dys_resid_{i-1}.rds")))
}


##############################################
#### Pick top up- & down- regulated genes ####
##############################################

for (i in 1:5){
  res.bx <- readRDS(file=file.path(out_dir, glue("dys_genes_{i-1}.rds")))
  res.bx.pos <- res.bx[res.bx$t>0,]
  res.bx.neg <- res.bx[res.bx$t<0,]
  res.bx.pos.top <- head(res.bx.pos[order(res.bx.pos$t,decreasing=TRUE),], 100)
  res.bx.neg.top <- head(res.bx.neg[order(res.bx.neg$t,decreasing=FALSE),], 100)
  res.bx.top <- rbind(res.bx.pos.top, res.bx.neg.top)
  genes <- rownames(res.bx.top)
  
  pcga1.dis.train <- pcga1.dis.logcpm[genes,pcga1.dis.train.inds[[i]]]
  pcga1.val.train <- pcga1.val.logcpm[genes,pcga1.val.train.inds[[i]]]
  pcga2.train <- pcga2.logcpm[genes,pcga2.train.inds[[i]]]
  gse.train <- gse[genes,gse.train.inds[[i]]]
  
  pcga1.dis.train <- pcga1.dis.logcpm[genes,pcga1.dis.train.inds[[i]]]
  pcga1.val.train <- pcga1.val.logcpm[genes,pcga1.val.train.inds[[i]]]
  pcga2.train <- pcga2.logcpm[genes,pcga2.train.inds[[i]]]
  gse.train <- gse[genes,gse.train.inds[[i]]]
  
  pcga1.dis.valid <- pcga1.dis.logcpm[genes,pcga1.dis.valid.inds[[i]]]
  pcga1.val.valid <- pcga1.val.logcpm[genes,pcga1.val.valid.inds[[i]]]
  pcga2.valid <- pcga2.logcpm[genes,pcga2.valid.inds[[i]]]
  gse.valid <- gse[genes,gse.valid.inds[[i]]]
  
  pcga1.dis.test <- pcga1.dis.logcpm[genes,pcga1.dis.test.inds[[i]]]
  pcga1.val.test <- pcga1.val.logcpm[genes,pcga1.val.test.inds[[i]]]
  pcga2.test <- pcga2.logcpm[genes,pcga2.test.inds[[i]]]
  gse.test <- gse[genes,gse.test.inds[[i]]]
  
  out_dir <- "flexible_fusion"

  saveRDS(pcga1.dis.train, file.path(out_dir, glue("PCA1_dis_train{i-1}.rds")))
  saveRDS(pcga1.val.train, file.path(out_dir, glue("PCA1_val_train{i-1}.rds")))
  saveRDS(pcga2.train, file.path(out_dir, glue("PCA2_train{i-1}.rds")))
  saveRDS(gse.train, file.path(out_dir, glue("Colorado_train{i-1}.rds")))
  
  saveRDS(pcga1.dis.valid, file.path(out_dir, glue("PCA1_dis_valid{i-1}.rds")))
  saveRDS(pcga1.val.valid, file.path(out_dir, glue("PCA1_val_valid{i-1}.rds")))
  saveRDS(pcga2.valid, file.path(out_dir, glue("PCA2_valid{i-1}.rds")))
  saveRDS(gse.valid, file.path(out_dir, glue("Colorado_valid{i-1}.rds")))
  
  saveRDS(pcga1.dis.test, file.path(out_dir, glue("PCA1_dis_test{i-1}.rds")))
  saveRDS(pcga1.val.test, file.path(out_dir, glue("PCA1_val_test{i-1}.rds")))
  saveRDS(pcga2.test, file.path(out_dir, glue("PCA2_test{i-1}.rds")))
  saveRDS(gse.test, file.path(out_dir, glue("Colorado_test{i-1}.rds")))
  
  # residuals
  resid <- readRDS(file=file.path(reg_output, glue("dys_resid_{i-1}.rds")))
  resid <- resid[genes,]
  saveRDS(resid, file.path(reg_output, glue("dys_resid_{i-1}_top_genes.rds")))
}