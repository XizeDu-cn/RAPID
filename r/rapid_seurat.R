#' RAPID Seurat v4 / v5 Interoperability Wrapper
#'
#' Runs read-aware RAPID (when `molecule_h5` or `bam_path` is supplied) or
#' count-only RAPID (chemistry-matched amplification profile) directly on a
#' Seurat object via Python (`rapid-sc`),
#' adding:
#'   - `RAPID` assay (`counts` = posterior expectation E[x | y], `data` = log1p-CP10k)
#'   - `RAPID_pi0` assay (posterior target-zero probability P(x = 0 | y))
#'   - `Misc(object, "rapid_adata")` reference for calibrated Barnard-Rubin DE
#'
#' @param seurat_obj A Seurat v4 or v5 object containing raw UMI counts.
#' @param assay Source assay containing integer UMI counts (default: "RNA").
#' @param molecule_h5 Optional path to 10x Cell Ranger `molecule_info.h5`.
#' @param bam_path Optional path to aligned BAM file with CB/CR, UB/UR, GX/GN tags.
#' @param dictionary Chemistry-matched amplification profile name for count-only RAPID (default: "human_pbmc").
#' @param saturation Optional scalar sequencing saturation `S_obs` in (0, 1).
#' @param relative_depth Optional target relative sequencing depth `p` in (0, 1].
#' @param n_draws Number of posterior count draws for multiple imputation (default: 10).
#' @param rapid_bin Path to `rapid` CLI executable (default: "rapid").
#' @return Updated Seurat object with `RAPID` and `RAPID_pi0` assays.
run_rapid_seurat <- function(
  seurat_obj,
  assay = "RNA",
  molecule_h5 = NULL,
  bam_path = NULL,
  dictionary = "human_pbmc",
  saturation = NULL,
  relative_depth = NULL,
  n_draws = 10L,
  epochs = 250L,
  device = "auto",
  rapid_bin = "rapid"
) {
  if (!requireNamespace("Seurat", quietly = TRUE)) {
    stop("Package 'Seurat' is required.")
  }
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("Package 'reticulate' is required to exchange sparse matrices with Python rapid-sc.")
  }

  raw_mat <- tryCatch(
    Seurat::GetAssayData(seurat_obj, assay = assay, layer = "counts"),
    error = function(e) Seurat::GetAssayData(seurat_obj, assay = assay, slot = "counts")
  )
  # Transpose from Seurat (genes x cells) to AnnData (cells x genes)
  mat_t <- Matrix::t(raw_mat)

  ad <- reticulate::import("anndata", convert = FALSE)
  pd <- reticulate::import("pandas", convert = FALSE)
  rp <- reticulate::import("rapid", convert = FALSE)

  obs_df <- pd$DataFrame(seurat_obj@meta.data, index = colnames(seurat_obj))
  var_df <- pd$DataFrame(
    list(gene_symbol = rownames(seurat_obj)),
    index = rownames(seurat_obj)
  )
  adata <- ad$AnnData(X = mat_t, obs = obs_df, var = var_df)

  rp$fit_transform(
    adata,
    molecule_h5 = molecule_h5,
    bam_path = bam_path,
    dictionary = dictionary,
    relative_depth = relative_depth,
    sequencing_saturation = saturation,
    n_draws = as.integer(n_draws),
    max_epochs = as.integer(epochs),
    device = device
  )

  pmean <- reticulate::py_to_r(adata$layers[["rapid_mean"]])
  pi0   <- reticulate::py_to_r(adata$layers[["rapid_pi0"]])
  rg    <- as.numeric(reticulate::py_to_r(adata$var[["rapid_rg"]]))

  pmean_gxc <- Matrix::Matrix(t(pmean), sparse = FALSE)
  rownames(pmean_gxc) <- rownames(seurat_obj)
  colnames(pmean_gxc) <- colnames(seurat_obj)

  pi0_gxc <- Matrix::Matrix(t(pi0), sparse = FALSE)
  rownames(pi0_gxc) <- rownames(seurat_obj)
  colnames(pi0_gxc) <- colnames(seurat_obj)

  seurat_obj[["RAPID"]] <- Seurat::CreateAssayObject(counts = pmean_gxc)
  seurat_obj <- Seurat::NormalizeData(seurat_obj, assay = "RAPID", verbose = FALSE)
  seurat_obj[["RAPID_pi0"]] <- Seurat::CreateAssayObject(counts = pi0_gxc)
  seurat_obj[["RAPID"]]@meta.features$rapid_rg <- rg
  Seurat::Misc(seurat_obj, slot = "rapid_adata") <- adata
  return(seurat_obj)
}

#' Run Calibrated Barnard-Rubin Differential Expression on a RAPID Seurat Object
#'
#' @param seurat_obj Seurat object previously processed by `run_rapid_seurat()`.
#' @param groupby Metadata column in `seurat_obj@meta.data` defining cell groups.
#' @param group1 Optional target group name (NULL runs one-vs-rest across all groups).
#' @param reference Reference group name or "rest" (default: "rest").
#' @param method Within-draw statistical test: "welch" (default) or "wilcoxon".
#' @return A data.frame with calibrated `qval`, `log2FC`, `raw_log2FC`, and `rescued_by_rapid`.
find_rapid_markers <- function(
  seurat_obj,
  groupby,
  group1 = NULL,
  reference = "rest",
  method = "welch"
) {
  adata <- Seurat::Misc(seurat_obj, slot = "rapid_adata")
  if (is.null(adata)) {
    stop("No `rapid_adata` found in `Misc(seurat_obj)`. Run `run_rapid_seurat()` first.")
  }
  rp <- reticulate::import("rapid", convert = FALSE)
  adata$obs[[groupby]] <- as.character(seurat_obj@meta.data[[groupby]])
  res_py <- rp$de(
    adata,
    groupby = groupby,
    group1 = group1,
    reference = reference,
    method = method
  )
  return(reticulate::py_to_r(res_py))
}
