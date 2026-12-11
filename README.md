# Fetal ultrasound standard-plane recognition

DeepEcho ML Engineer Intern test. A 6-class classifier (fetal abdomen, brain, femur, thorax, maternal cervix, other) trained on the public FETAL_PLANES_DB, evaluated on patients never seen during training, exported to ONNX and TensorRT, with a runtime agreement study.

Report: [`report.pdf`](report.pdf) · Exported model: [`plane_classifier.onnx`](plane_classifier.onnx)

## Results

Selected model: **ConvNeXt-Tiny** (ImageNet-pretrained, timm), chosen on validation macro-F1 among 7 runs ([`results/experiments.md`](results/experiments.md)).

Test set: 2,611 images from 353 patients never seen in training (patient-grouped, stratified split).

| Metric | Test | 95% CI (patient bootstrap) |
| --- | --- | --- |
| Macro-F1 | **0.945** | 0.931 to 0.957 |
| Balanced accuracy | **0.958** | 0.947 to 0.968 |
| Accuracy | 0.953 | |
| Macro ROC-AUC (one-vs-rest) | 0.992 | |

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Fetal abdomen | 0.887 | 0.947 | 0.916 |
| Fetal brain | 0.986 | 0.989 | 0.987 |
| Fetal femur | 0.830 | 0.929 | 0.876 |
| Fetal thorax | 0.935 | 0.972 | 0.953 |
| Maternal cervix | 1.000 | 0.997 | 0.998 |
| Other | 0.963 | 0.914 | 0.938 |

Runtime agreement on the same 2,611 test tensors (Tesla T4, batch-1 latency, [`results/runtime_comparison.md`](results/runtime_comparison.md)):

| Runtime | Top-1 agreement vs PyTorch | Max abs. prob. difference | Latency |
| --- | --- | --- | --- |
| PyTorch FP32 | reference | 0 | 6.69 ms |
| ONNX Runtime FP32 (CUDA) | 100% | 1.9e-6 | 62.5 ms (4.8 ms alone, see below) |
| TensorRT FP32 | 100% | 1.9e-6 | 5.47 ms |
| TensorRT FP16 | 100% | 1.3e-2 | 2.09 ms |

The ONNX Runtime latency in the shared comparison process is a benchmark artifact: `src/bench_ort.py` measures 4.8 ms with the GPU otherwise free and 62 ms when 12.5 GB of GPU memory is taken, because cuDNN then lacks workspace for its fast convolution kernels ([`results/ort_latency_diagnosis.json`](results/ort_latency_diagnosis.json), [`results/ort_latency_lowmem.json`](results/ort_latency_lowmem.json)).

Main failure mode: 67% of errors are non-standard frames ("Other") predicted as a standard plane, mostly other long bones taken for a femur. Details in the report and in `results/test_errors.csv`, `results/test_worst_errors.png`, `results/test_gradcam_errors.png`.

The ONNX file is stored with Git LFS (`git lfs install` before cloning to get the real file).

## Repository layout

| Path | Content |
| --- | --- |
| `environment.yml` | Conda environment (exact versions used for the results) |
| `src/split.py` | Patient-grouped train / val / test split, leak check, exploration tables |
| `src/common.py` | Shared preprocessing (letterbox, resize, normalization), model factory |
| `src/dataset.py` | Image cache, ultrasound-specific augmentations, PyTorch Dataset |
| `src/train.py` | Fine-tuning with AMP, class-weighted loss or sampler, cosine schedule, early stopping |
| `src/metrics.py` | Macro-F1, balanced accuracy, per-class table, ECE, ROC-AUC |
| `src/summarize_runs.py` | Ranks all experiments on validation macro-F1 |
| `src/evaluate.py` | Test metrics, patient-level bootstrap CI, confusion matrix, slices, error analysis, Grad-CAM |
| `src/export.py` | ONNX export, TensorRT FP32/FP16 engines, PyTorch vs ONNX Runtime vs TensorRT comparison |
| `src/bench_ort.py` | ONNX Runtime GPU latency diagnosis (node placement, cuDNN search modes, I/O binding) |
| `src/infer.py` | Inference on new images with the ONNX model and an "uncertain" threshold |
| `app/demo.py` | Gradio web demo: upload an image, see the plane, probabilities and an occlusion map (ONNX model only) |
| `notebooks/demo_on_colab.ipynb` | Starts the web demo on Colab with a public link and test-set examples |
| `notebooks/run_on_colab.ipynb` | The full pipeline as run on a Colab T4 GPU |
| `results/` | All metrics, tables and figures |

## Reproduce

```bash
conda env create -f environment.yml
conda activate deepecho-planes
pip install tensorrt-cu12            # only on a machine with an NVIDIA GPU

# Data: the dataset zip from the test link, unzipped into data/raw
python src/split.py   --csv data/raw/FETAL_PLANES_DB_data_no_train.csv --images data/raw/Images
python src/train.py   --images data/raw/Images --out checkpoints/convnext_tiny_weights --arch convnext_tiny --lr 1e-4 --batch-size 48
python src/summarize_runs.py
python src/evaluate.py --checkpoint checkpoints/convnext_tiny_weights/best.pt --subset test
python src/export.py   --checkpoint checkpoints/convnext_tiny_weights/best.pt
python src/infer.py    path/to/image.png --threshold 0.5
```

Or open `notebooks/run_on_colab.ipynb` in Google Colab with a T4 GPU and run all cells.

Seeds are fixed, but GPU training is not bit-for-bit deterministic (cuDNN kernel selection), so a re-run reproduces the metrics within a small margin rather than to the last digit. The evaluation, export and comparison scripts are deterministic given a checkpoint.

## Web demo

`app/demo.py` serves the exported ONNX model as a small web page (Gradio): upload an ultrasound image to get the predicted plane, the six probabilities, an "Uncertain (treat as Other)" verdict below a chosen confidence threshold, and an occlusion map showing which regions the decision depends on. It needs only the ONNX file, not PyTorch.

```bash
pip install gradio
python app/demo.py --model plane_classifier.onnx            # local page at http://127.0.0.1:7860
```

On Colab, `notebooks/demo_on_colab.ipynb` downloads the model and some test images and prints a temporary public link.

## Data

FETAL_PLANES_DB (Burgos-Artizzu et al., *Scientific Reports* 10, 10200, 2020): 12,400 images from 1,792 patients, two hospitals in Barcelona, several operators and machines. Images are not included in this repository.

## Libraries and weights

PyTorch, torchvision, timm (ImageNet-pretrained weights from the timm model hub), scikit-learn, pandas, NumPy, Pillow, matplotlib, ONNX, ONNX Runtime, TensorRT, pytorch-grad-cam (grad-cam), tqdm.

## Use of AI assistance

Declared as required by the test rules: the code and report were written with the help of an AI assistant (Claude, by Anthropic), used as a pair programmer. Every design choice was discussed and every line reviewed and understood by the author, who can explain all of it.
