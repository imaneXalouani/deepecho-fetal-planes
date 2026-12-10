"""Report text. Numbers in braces are filled from results/ by make_report.py."""

NARRATIVE = {
    "subtitle": (
        "DeepEcho ML Engineer Intern test · Imane Alouani · December 2026 · "
        "Code: github.com/imaneXalouani/deepecho-fetal-planes"
    ),
    "split": (
        "FETAL_PLANES_DB: 12,400 images, 1,792 patients, 6 classes, about 6:1 imbalance (Other vs Abdomen). "
        "The CSV provided has the official train/test column removed, so the split was built here. "
        "Patients have 1 to 88 images, often near-duplicate frames, so a random image split would leak "
        "patients into test and inflate scores. All splits are <b>grouped by patient and stratified by class</b> "
        "(scikit-learn StratifiedGroupKFold): test = 1/5 of patients ({te} images, {tep} patients), "
        "validation = 1/6 of the rest ({va} images, {vap} patients), train = {tr} images ({trp} patients). "
        "A check in code asserts that no patient is in two splits. The test set was used once, at the end."
    ),
    "model": (
        "Transfer learning from ImageNet weights (timm). Images are letterboxed (aspect ratio kept, black "
        "padding, as stretching distorts lengths), cached once at 256 px, resized to 224 px, gray channel "
        "repeated 3 times. Augmentations mimic variation between scans: rotation ±15°, shift 5%, zoom 0.9 to 1.1, "
        "brightness and contrast ±20%, light blur; no vertical flip (the probe is always at the top). "
        "Recipe: AdamW (lr 3e-4, 1e-4 for ConvNeXt), weight decay 0.05, 1 warm-up epoch then cosine decay, "
        "label smoothing 0.1, square-root inverse-frequency class weights, mixed precision, 20 epochs, early "
        "stopping and model selection on <b>validation macro-F1</b>. Seven runs, one question each:"
    ),
    "run_names": {
        "convnext_tiny_weights": "ConvNeXt-Tiny, class weights (selected)",
        "resnet18_weights": "ResNet-18, class weights (baseline)",
        "effb0_sampler": "EfficientNet-B0, weighted sampler",
        "effb0_no_imbalance": "EfficientNet-B0, no imbalance handling",
        "effb0_weights_hflip": "EfficientNet-B0, class weights + h-flip",
        "effb0_weights": "EfficientNet-B0, class weights",
        "effb0_scratch": "EfficientNet-B0, from scratch",
    },
    "experiments": (
        "<b>What worked:</b> ImageNet pretraining (+3.1 points of macro-F1 over the same model from scratch) and "
        "a larger modern backbone (ConvNeXt-Tiny, +1.3 points over ResNet-18). <b>What did not help:</b> the "
        "imbalance strategies (class weights, sampler, none) differ by less than 0.004, within validation noise: "
        "with at least 700 images in the rarest class, a pretrained model is not hurt much by a 6:1 imbalance. "
        "Horizontal flips gave no gain and were left out. Training from scratch converged slowly and stayed "
        "3 points behind."
    ),
    "eval_intro": (
        "Metrics suited to imbalanced data: macro-F1 and balanced accuracy weight every class equally; "
        "per-class recall shows which planes are missed. Confidence intervals resample <b>patients</b>, not "
        "images, because images of one patient are correlated."
    ),
    "test_numbers": (
        "Test, {n} images: <b>macro-F1 {f1:.3f}</b> (95% CI {f1lo:.3f} to {f1hi:.3f}), "
        "<b>balanced accuracy {bacc:.3f}</b> ({blo:.3f} to {bhi:.3f}), accuracy {acc:.3f}, "
        "macro ROC-AUC {auc:.3f}, ECE {ece:.3f}. Test is slightly below validation ({vf1:.3f}), "
        "as expected after selecting the model on validation."
    ),
    "failures": [
        "<b>The dangerous direction dominates.</b> 82 of the 122 test errors (67%) are non-standard frames "
        "(Other) called a standard plane: Other as Femur 39, as Thorax 22, as Abdomen 13, as Brain 8. "
        "Inspection of the most confident errors shows why: Other contains near-miss views of the same anatomy, "
        "such as other long bones (humerus, tibia) that look like a femur, or body cross-sections slightly off "
        "the abdominal-circumference or four-chamber level. The boundary is defined by a clinical rule, not by "
        "appearance, so part of these errors is inherent label ambiguity. Femur precision (0.830) is the weakest "
        "per-class number for the same reason.",
        "<b>Errors cluster by patient</b> (122 errors in 79 of 353 test patients, 11 in a single patient, many "
        "near-identical frames), which supports patient-level evaluation. <b>Grad-CAM</b> on the worst errors "
        "highlights the anatomy, not on-screen text or calipers: no sign of shortcut learning. "
        "<b>Slices:</b> the rare \"Other\" ultrasound machine (84 test images) has the lowest macro-F1 (0.755), "
        "a domain-shift warning; the two main machines score 0.917 and 0.947. Brain sub-planes are recognized "
        "at 0.99 or more, except brain images labelled \"Other\" sub-plane (0.875).",
        "<b>A confidence threshold is a weak guard here:</b> rejecting predictions below 0.8 drops 3.8% of images "
        "but removes only 27 of the 82 dangerous errors. Label smoothing compresses confidences (ECE 0.082, "
        "mostly under-confidence), so the scores need calibration before they can gate a measurement.",
    ],
    "export": (
        "The selected model was exported to ONNX (opset 17, dynamic batch, one self-contained 111 MB file, "
        "checked with onnx.checker), run in ONNX Runtime (CUDA provider), and compiled with TensorRT 11.5 into "
        "FP32 and FP16 engines (optimization profile tuned for batch 1, the live-video case). TensorRT 11 no "
        "longer has an FP16 builder flag, so the FP16 engine is built from an FP16 copy of the ONNX graph "
        "(FP32 inputs and outputs) in a strongly typed network. All runtimes received the identical "
        "preprocessed tensors for the {n} test images. Tesla T4; latency is the median of 200 batch-1 runs."
    ),
    "export_comment": (
        "All four runtimes give the <b>same top-1 class on 100% of test images</b> and the same macro-F1. "
        "FP32 differences are floating-point noise (at most 2e-6); FP16 differences are larger (up to 0.013 in "
        "probability) but flip no prediction. TensorRT FP16 is 3.2 times faster than PyTorch (2.1 ms vs 6.7 ms), "
        "well within the 33 ms budget of a 30 fps video. The slow ONNX Runtime figure (62.5 ms) is a benchmark "
        "artifact, diagnosed with src/bench_ort.py: alone on the GPU it runs in 4.8 ms with every node on CUDA, "
        "and it slows to 62 ms when 12.5 GB of GPU memory is taken, as by PyTorch and the TensorRT engines in "
        "the shared comparison process, because cuDNN then lacks workspace for its fast convolution kernels."
    ),
    "next": [
        "<b>Live video:</b> per-frame TensorRT FP16 inference on the ultrasound fan, probabilities smoothed over "
        "the last frames (exponential moving average), and a plane announced only when one class stays above a "
        "calibrated threshold for several frames; otherwise the screen shows \"searching\". The most confident "
        "stable frame is kept for measurement. Training images are well-chosen frozen frames, so video adds "
        "motion blur and transitions; fine-tuning on video clips is the main open step.",
        "<b>Safety and accuracy:</b> temperature scaling for calibration, then per-class thresholds tuned on "
        "validation to cut Other-as-plane errors; a cost-sensitive loss penalizing that direction; more varied "
        "Other examples (long bones, off-level cuts). <b>Robustness:</b> patient-grouped k-fold for tighter "
        "estimates and external validation on another hospital and machine.",
    ],
    "credits": (
        "Libraries: PyTorch, torchvision, timm (ImageNet weights for ResNet-18, EfficientNet-B0, ConvNeXt-Tiny), "
        "scikit-learn, pandas, NumPy, Pillow, matplotlib, ONNX, ONNX Runtime, TensorRT, pytorch-grad-cam, "
        "ReportLab. Data: Burgos-Artizzu et al., Sci. Rep. 10, 10200 (2020). "
        "AI assistance declared: code and report were written with an AI assistant (Claude, Anthropic) as a "
        "pair programmer; every choice and line was reviewed and is understood by the author."
    ),
}
