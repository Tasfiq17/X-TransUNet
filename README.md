# X-TransUNet: explainable federated chest X-ray lung segmentation

Code accompanying the manuscript "X-TransUNet: An Explainable Federated Learning Framework for Chest X-Ray Lung Segmentation" (submitted to Computerized Medical Imaging and Graphics).

## Contents
- `project_A_NEW_GC_4.ipynb` - full Colab pipeline: data indexing and 80/20 per-client split (seed 42), TransUNetMini, Flower/FedAvg simulation (15 rounds, 1 local epoch, Adam 1e-4, batch 8), centralized baseline, no-ViT ablation, three earlier repetitions, attention and Grad-CAM audits, JSRT external evaluation (original single runs).
- `colab_patch_standalone.ipynb` - self-contained notebook (executed, with outputs) that loads the saved checkpoints and computes the lung-area chance level, the Grad-CAM / Grad-CAM++ audits, per-client and per-seed values, the paired bootstrap, and the qualitative figures.
- `colab_repeats_covidqu.ipynb` - seeded repetitions (5 seeds x federated / centralized / no-ViT, PyTorch FedAvg), statistics, shuffled-attention control, COVID-QU-Ex zero-shot evaluation. Resumable; writes `final_results.json`.
- `colab_addon_jsrt_perimage.ipynb` - inference-only add-on: the 15 seeded checkpoints on JSRT and COVID-QU-Ex with per-image Dice, lower-tail statistics and paired bootstrap (writes `addon_results.json`).
- `colab_central_reset.ipynb` - trains the optimizer-matched centralized arm (fresh Adam every epoch, 5 seeds), then compares all four arms in-domain and zero-shot on JSRT and COVID-QU-Ex (writes `central_reset_results.json`).
- `colab_audit_heads_gradcam.ipynb` - inference-only audit v2: per-head attention with held-out head selection, shuffled control for Grad-CAM, and Grad-CAM at several layers/resolutions (writes `audit_v2_results.json`).
- `results/central_reset_results.json`, `results/audit_v2_summary.json` - outputs of the two notebooks above (the per-model `audit_v2_results.json` is large and kept in Drive).
- `results/addon_results.json` - output of the add-on notebook (per-image Dice and lower-tail statistics on JSRT and COVID-QU-Ex).
- `results/final_results_repeats.json` - output of `colab_repeats_covidqu.ipynb` (used by `make_figures.py` for Figures 6 and 12, together with the two files above; Figure 10 uses `audit_v2_summary.json`).
- `results/results.json` - numbers behind every chart, copied from the printed notebook outputs.
- `make_figures.py`, `make_fig_pipeline.py` - regenerate the vector chart figures and the pipeline figure: `python make_figures.py out/ && python make_fig_pipeline.py out/pipeline.pdf`.

## Data (not redistributed here)
Montgomery County and Shenzhen chest X-ray sets (U.S. National Library of Medicine; Jaeger et al., 2014; masks: Candemir et al., 2014) JSRT (Shiraishi et al., 2000; masks: van Ginneken et al., 2006) and COVID-QU-Ex (https://www.kaggle.com/datasets/anasmohammedtahir/covidqu). Download them from their original sources and place them as described in the first notebook cells.

## Notes
- Dice/IoU are computed per mini-batch of up to 8 images (pixels pooled across the batch) and averaged weighted by batch size.
- The quantitative explainability audit uses Grad-CAM weighting; the qualitative figures use Grad-CAM++ (pytorch-grad-cam).
- In the original Flower runs, seeds were set in the Colab driver process only; Flower worker processes are not seeded. The five-seed repetitions use a direct PyTorch FedAvg implementation in which initialization and mini-batch order are seeded (GPU kernels are not forced to be deterministic).
- COVID-QU-Ex (Tahir et al., 2021) is used only as a zero-shot external test; its lung masks were bootstrapped from networks trained on Montgomery/Shenzhen masks.

## Licence and citation
Code: MIT (see `LICENSE`). Public repository: https://github.com/Tasfiq17/X-TransUNet . Cite via `CITATION.cff`.
