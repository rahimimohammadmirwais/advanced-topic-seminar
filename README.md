# Spatial-domain analysis of a HER2+ breast cancer section

Finding tissue regions in a breast tumour from gene expression and spot positions, using Python and Scanpy.

![Annotated regions on the tissue](results_figures_tables/fig3_spatial.png)

## Data
Section H1 of the HER2-positive Spatial Transcriptomics dataset from Andersson et al., *Nature Communications* 12:6012 (2021), [doi:10.1038/s41467-021-26271-2](https://doi.org/10.1038/s41467-021-26271-2), files from [almaan/her2st](https://github.com/almaan/her2st). It has 613 spots and 15,029 genes.

## Method
1. Quality control: 612 spots and 12,491 genes kept
2. Normalisation, log transform, 2,000 highly variable genes, PCA
3. Leiden clustering (resolution 0.8, 6 clusters) and UMAP
4. Region labels from marker genes, the H&E image and the authors' annotation

## Results
The six regions are tumour-enriched, adipose, normal-like gland and three mixed immune-enriched regions.

| Metric | Value |
|---|---|
| ARI / NMI, 6 clusters vs reference | 0.322 / 0.406 |
| ARI / NMI, broad domains | 0.532 / 0.469 |
| Spatial coherence (permutation mean) | 0.482 (0.216) |
| Silhouette | -0.002 |

![UMAP](results_figures_tables/fig2_umap.png)

## Limitations
- One section from one patient, so the results do not generalise.
- Each spot contains several cells, so labels describe regions, not cell types.
- The reference comes from expression clustering, not pathologist labels, so the scores measure agreement rather than accuracy.
- The near-zero silhouette shows that the clusters are weakly separated.

## How to run
Download the data as described in [README_data_download.md](README_data_download.md), then run `analysis.py` or `analysis.ipynb` from this folder.

## Use of AI
I used Claude (Anthropic) to help find the dataset files, draft and troubleshoot the Scanpy pipeline, and suggest region labels. I reviewed the thresholds, resolution and labels, and ran the analysis myself.

## Author
Rahimi Mohammad Mirwais, Artificial Intelligence student at Yunnan University
