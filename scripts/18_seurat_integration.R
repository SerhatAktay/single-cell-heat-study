# Seurat integration (CCA and RPCA) of the two time points, for comparison with Harmony.
# Seurat lives in the project library .Rlib. Input is written to data/results/seurat/ by 19_compare_integration.py export.
.libPaths(c(file.path(getwd(), ".Rlib"), .libPaths()))
suppressMessages({library(Seurat); library(Matrix)})
set.seed(0)
options(future.globals.maxSize = 8 * 1024^3)
d <- "data/results/seurat"
m <- as(readMM(file.path(d, "counts.mtx")), "CsparseMatrix")
cells <- read.delim(file.path(d, "cells.tsv"), row.names = 1)
rownames(m) <- readLines(file.path(d, "genes.txt")); colnames(m) <- rownames(cells)
s <- CreateSeuratObject(m, meta.data = cells)
s[["RNA"]] <- split(s[["RNA"]], f = s$time)
s <- NormalizeData(s, verbose = FALSE)
s <- FindVariableFeatures(s, nfeatures = 2000, verbose = FALSE)
s <- ScaleData(s, verbose = FALSE)
s <- RunPCA(s, npcs = 30, verbose = FALSE)
save <- function(name) write.table(Embeddings(s, name), file.path(d, paste0(name, ".tsv")), sep = "\t", quote = FALSE)
save("pca")
for (x in list(list(CCAIntegration, "cca"), list(RPCAIntegration, "rpca"))) {
  s <- IntegrateLayers(s, method = x[[1]], orig.reduction = "pca", new.reduction = x[[2]], verbose = FALSE)
  save(x[[2]])
  cat("done", x[[2]], "\n")
}
cat("Seurat", as.character(packageVersion("Seurat")), "\n")
