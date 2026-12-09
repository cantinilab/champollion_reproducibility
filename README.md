# CHAMPOLLION reproducibility

This is the repository to reproduce experiments of the paper **CHAMPOLLION: Robust Multi-Omics Integration via Inverse Optimal Transport Using Paired Cells**. The standalone package is available [here](https://github.com/cantinilab/champollion).

| Experiment / paper figure | Scripts, notebooks and configs |
| --- | --- |
| Benchmarks and ablations — Fig. 2b,c,e,g; Supp. Figs. 2–3 | [Benchmark and ablation plots](local_analysis/reproducibility/Benchmark/Quant_metrics_plots.ipynb) (run instructions in the final section); [PBMC transport plan and UMAPs](local_analysis/reproducibility/Benchmark/quali_outputs.ipynb). |
| Gene–protein interactions — Fig. 3; Supp. Tables 1–2 | [Interaction analysis, plots and enrichment](local_analysis/reproducibility/cite_interpretability/Fig3_repro.ipynb). |
| A-matrix precision comparison and stability — Supp. Figs. 1, 4 | [Create nested bridges](local_analysis/reproducibility/cite_interpretability/create_sensitivity_data.py); [fitting configs](configs/A_sensitivity/); [analysis notebook](local_analysis/reproducibility/cite_interpretability/Supp_analysis.ipynb). |
| Human Tonsil Atlas integration — Fig. 4b–f; Supp. Figs. 5–8 | [DRVI embeddings](local_analysis/reproducibility/hta_interpretability/get_drvi_embeddings.py); [CHAMPOLLION config](configs/hta.yaml); [integration, label transfer and latent-factor analysis](local_analysis/reproducibility/hta_interpretability/integration_quality_drvi.ipynb). |
| Human Tonsil Atlas regulatory interpretation — Fig. 4f; Supp. Tables 4–5 | [Motif analysis](local_analysis/reproducibility/hta_interpretability/motif_analysis.ipynb); [TF enrichment](local_analysis/reproducibility/hta_interpretability/get_tfs.ipynb); [latent-factor examples and pathway enrichment](local_analysis/reproducibility/hta_interpretability/DR_examples.ipynb). |

Benchmark plots can be redrawn from the bundled results without rerunning experiments. Other analyses require the datasets and fitted models referenced in their notebooks.
