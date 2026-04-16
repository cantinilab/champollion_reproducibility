library(Seurat)
library(Signac)
library(dplyr)

args = commandArgs(trailingOnly=TRUE)
mod2 <- args[1]
save.path <- args[2]
mod1 <- "RNA" # this is the reference modality
seed <- args[3]

set.seed(seed)

options(future.globals.maxSize = 2 * 1024^3)  # 2 GiB = 2048 MiB


obj.mod1 <- MuDataSeurat::ReadH5AD(paste0(save.path, "/mod1.h5ad"))
obj.mod2 <- MuDataSeurat::ReadH5AD(paste0(save.path, "/mod2.h5ad"))
obj.bridge <- MuDataSeurat::ReadH5MU(paste0(save.path, "/bridge.h5mu"))
# These matrices only contain raw counts and the RNA data should have celltypes
new_mod1_names = paste0(colnames(obj.mod1), "|", mod1)
new_mod2_names = paste0(colnames(obj.mod2), "|", mod2)
obj.mod1 <- RenameCells(
    obj.mod1,
    new.names = new_mod1_names
)
obj.mod2 <- RenameCells(
    obj.mod2,
    new.names = new_mod2_names
)


# preprocessing the bridge data
DefaultAssay(obj.bridge) <- mod1
obj.bridge <- SCTransform(obj.bridge, verbose = FALSE)
sct_variables <- VariableFeatures(obj.bridge)


DefaultAssay(obj.bridge) <- mod2
if (mod2 == "ATAC"){
obj.bridge <- RunTFIDF(obj.bridge)
obj.bridge <- FindTopFeatures(obj.bridge, min.cutoff = "q0")
} else {
VariableFeatures(obj.bridge) <- rownames(obj.bridge)
obj.bridge <- NormalizeData(obj.bridge, normalization.method = "CLR", margin = 2, assay = mod2)
obj.bridge <- ScaleData(obj.bridge, verbose=FALSE)
obj.bridge <- FindTopFeatures(obj.bridge, min.cutoff = "q0")
}

# preprocess the Rna unpaired data
obj.mod1 <- SCTransform(obj.mod1, verbose = FALSE) %>%
  RunPCA() %>%
  RunUMAP(dims = 1:50, return.model = TRUE)
dims.mod1 <- 1:50

# preprocess the Atac/Adt unpaired data
obj.mod2 <- RenameAssays(obj.mod2, RNA=mod2)
if (mod2 == "ATAC"){
obj.mod2 <- RunTFIDF(obj.mod2)
obj.mod2 <- FindTopFeatures(obj.mod2, min.cutoff = "q0")
obj.mod2 <- RunSVD(obj.mod2, verbose = FALSE)
dims.mod2 <- 2:50
mod2.reduction <- "lsiproject"
mod2_ref_red <- "lsi"
} else {
obj.mod2 <- NormalizeData(obj.mod2, normalization.method = "CLR", margin = 2, assay = mod2)
obj.mod2 <- ScaleData(obj.mod2, verbose=FALSE)
mod2.reduction <- "pcaproject"
mod2_ref_red <- "pca"
dims.mod2 <- 1:20
}

DefaultAssay(obj.bridge) <-  mod1
DefaultAssay(obj.mod1) <- "SCT"
if (mod2 == "ATAC"){
obj.mod1.ext <- PrepareBridgeReference(
  reference = obj.mod1, bridge = obj.bridge,
  bridge.ref.assay = mod1, bridge.query.assay = mod2,
  reference.reduction = "pca", reference.dims = dims.mod1,
  normalization.method = "SCT")
} else {
obj.mod1.ext <- PrepareBridgeReference(
  reference = obj.mod1, bridge = obj.bridge,
  bridge.ref.assay = mod1, bridge.query.assay = mod2,
  reference.reduction = "pca", reference.dims = dims.mod1,
  normalization.method = "SCT", supervised.reduction = "spca")
}

bridge.integration.anchor <- FindBridgeIntegrationAnchors(
    extended.reference = obj.mod1.ext, query = obj.mod2,
    reduction = mod2.reduction, dims = dims.mod2)
obj.integrate <- IntegrateEmbeddings(anchorset = bridge.integration.anchor, reference = obj.mod1.ext, query = obj.mod2)

# Transfer celltype annotations
bridge.transfer.anchor <- FindBridgeTransferAnchors(
  extended.reference = obj.mod1.ext, query = obj.mod2,
  reduction = mod2.reduction, dims = dims.mod2)

obj.mod2 <- MapQuery(
  anchorset = bridge.transfer.anchor, reference = obj.mod1.ext,
  query = obj.mod2,
  refdata = list(
    celltype = "celltype"),
  reduction.model = "umap")

# Transfer celltype annotations in the other direction
if (mod2 == "ADT"){
VariableFeatures(obj.mod2) <- rownames(obj.mod2)
obj.mod2 <- RunPCA(obj.mod2, verbose = FALSE)
}

DefaultAssay(obj.mod1) <- mod1
DefaultAssay(obj.bridge) <-  mod1
lognorm <- TRUE
if (lognorm){
obj.bridge <- NormalizeData(obj.bridge, normalization.method = "LogNormalize", assay = mod1)
obj.mod1 <- NormalizeData(obj.mod1, normalization.method = "LogNormalize", assay = mod1)
}
VariableFeatures(obj.bridge) <- sct_variables

DefaultAssay(obj.bridge) <-  mod2
obj.mod2.ext <- PrepareBridgeReference(
  reference = obj.mod2, bridge = obj.bridge,
  bridge.ref.assay = mod2, bridge.query.assay = mod1, # Do I need to lognormalize the RNA data then? I'll try both
  # todo: would like to put SCT there but then in FindBridgeTransferAnchors it fails because inside the FindTransferAnchors uses lognormalize as normalization by default
  reference.reduction = mod2_ref_red, reference.dims = dims.mod2,
  normalization.method = "LogNormalize")

bridge.transfer.anchor.bis <- FindBridgeTransferAnchors(
  extended.reference = obj.mod2.ext, query = obj.mod1,
  reduction ="pcaproject", dims = dims.mod1)

obj.mod1 <- MapQuery(
  anchorset = bridge.transfer.anchor.bis, reference = obj.mod2.ext,
  query = obj.mod1,
  refdata = list(
    celltype = "celltype"))

# get embeddings for unpaired data
latents.mod1 <- data.frame(obj.integrate@reductions$integrated_dr@cell.embeddings)[new_mod1_names,]
latents.mod2 <- data.frame(obj.integrate@reductions$integrated_dr@cell.embeddings)[new_mod2_names,]
write.csv(latents.mod1, file = paste0(save.path, "/latents_mod1.csv"))
write.csv(latents.mod2, file = paste0(save.path, "/latents_mod2.csv"))
write.csv(as.data.frame(as.matrix(obj.mod2[["prediction.score.celltype"]]@data)), file = paste0(save.path, "/ctp_preds_x2y.csv"))
write.csv(as.data.frame(as.matrix(obj.mod1[["prediction.score.celltype"]]@data)), file = paste0(save.path, "/ctp_preds_y2x.csv"))
