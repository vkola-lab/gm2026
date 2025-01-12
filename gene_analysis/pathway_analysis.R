
rm(list=ls())

library(enrichR)
library(glue)
library(biomaRt)
ensembl<-useEnsembl(biomart="genes",dataset="hsapiens_gene_ensembl")


# load databases
websiteLive = getOption("enrichR.live")
if (websiteLive) {
  listEnrichrSites()
  setEnrichrSite("Enrichr") # Human genes   
}
if (websiteLive) dbs = listEnrichrDbs()
dbs = c("MSigDB_Hallmark_2020", "KEGG_2021_Human", "BioCarta_2016")


# up genes
for (i in 1:5){
  
  gene.reg = readRDS(glue('dys_genes_{i}.rds'))
  gene.up = gene.reg[gene.reg$t>0,]
  gene.up = head(gene.up[order(gene.up$t,decreasing=TRUE),], 100)
  gene.up = rownames(gene.up)
  
  gene.mapping.up = getBM(attributes=c("ensembl_gene_id","hgnc_symbol"),
                       filters="ensembl_gene_id",mart=ensembl,values=gene.up)
  gene.up.symbol = gene.mapping.up$hgnc_symbol
  
  print(glue('======= fold{i} ======='))
  
  up_results = enrichr(gene.up.symbol, dbs)
  # plotEnrich(up_biocarta_results, showTerms=20, numChar=40, y="Count", orderBy="P.value")
  
  for (db in dbs) {
    saveRDS(up_results[[db]], glue('up_{db}_{i}.rds'))
  }
}


# down genes
for (i in 1:5){
  
  gene.reg = readRDS(glue('dys_genes_{i}.rds'))
  gene.down = gene.reg[gene.reg$t<0,]
  gene.down = head(gene.down[order(gene.down$t,decreasing=FALSE),], 100)
  gene.down = rownames(gene.down)
  
  gene.mapping.down = getBM(attributes=c("ensembl_gene_id","hgnc_symbol"),
                            filters="ensembl_gene_id",mart=ensembl,values=gene.down)
  gene.down.symbol = gene.mapping.down$hgnc_symbol
  
  print(glue('======= fold{i} ======='))
  
  down_results = enrichr(gene.down.symbol, dbs)
  
  for (db in dbs) {
    saveRDS(down_results[[db]], glue('down_{db}_{i}.rds'))
  }
}
