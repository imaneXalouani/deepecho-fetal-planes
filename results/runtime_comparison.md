Runtime comparison on 2611 test images, reference = PyTorch FP32. GPU: Tesla T4

| runtime             | precision   |   top1_agreement_vs_pytorch_% |   n_disagreements |   max_abs_diff_probs |   mean_abs_diff_probs |   max_abs_diff_logits |   macro_f1 |   accuracy |   latency_ms_batch1 |
|:--------------------|:------------|------------------------------:|------------------:|---------------------:|----------------------:|----------------------:|-----------:|-----------:|--------------------:|
| PyTorch             | FP32        |                           100 |                 0 |             0        |              0        |              0        |      0.945 |      0.953 |                6.69 |
| ONNX Runtime (CUDA) | FP32        |                           100 |                 0 |             1.91e-06 |              3e-08    |              6.08e-06 |      0.945 |      0.953 |               62.5  |
| TensorRT            | FP32        |                           100 |                 0 |             1.91e-06 |              1.96e-08 |              4.77e-06 |      0.945 |      0.953 |                5.47 |
| TensorRT            | FP16        |                           100 |                 0 |             0.0135   |              0.000125 |              0.0327   |      0.945 |      0.953 |                2.09 |
