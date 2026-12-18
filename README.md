# Deep Learning Lab

**College:** BMS College of Engineering  
**Course:** Deep Learning Laboratory

## Programs

| No. | Program | File |
|---|---|---|
| 7 | Hugging Face Hub, NumPy Convolution and Max-Pooling, and Basic CNN for CIFAR-10 | [`cnn_cifar10_huggingface.py`](cnn_cifar10_huggingface.py) |
| 8 | Residual Connections, Transfer Learning, Feature Maps and Grad-CAM on CIFAR-10 | [`residual_cnn_transfer_gradcam.py`](residual_cnn_transfer_gradcam.py) |
| 11 | AG News Multi-Kernel 1D CNN, Mean-Pooling Baseline and Character-Word Fusion | [`ag_news_multikernel_cnn.py`](ag_news_multikernel_cnn.py) |
| 12 | NumPy Vanilla RNN, BPTT, Numerical Gradient Check and Hidden States | [`numpy_rnn_bptt_mfcc.py`](numpy_rnn_bptt_mfcc.py) |

All outputs below were produced by running each program as it is, on CPU. Each program's output images are in its own folder: [`cnn_cifar10_huggingface_output`](cnn_cifar10_huggingface_output), [`residual_cnn_transfer_gradcam_output`](residual_cnn_transfer_gradcam_output), [`ag_news_multikernel_cnn_output`](ag_news_multikernel_cnn_output) and [`numpy_rnn_bptt_mfcc_output`](numpy_rnn_bptt_mfcc_output).

---

## Program 7: Hugging Face Hub, NumPy Convolution and Max-Pooling, and Basic CNN for CIFAR-10

**File:** [`cnn_cifar10_huggingface.py`](cnn_cifar10_huggingface.py)

```bash
pip install numpy matplotlib torch datasets huggingface_hub pillow
python cnn_cifar10_huggingface.py
```

### Output

**Console output (part 1 of 2)**

![Program 7 console output, part 1](cnn_cifar10_huggingface_output/01_console_output_part1.png)

**Console output (part 2 of 2)**

![Program 7 console output, part 2](cnn_cifar10_huggingface_output/02_console_output_part2.png)

**Convolution and max-pooling with NumPy**

![NumPy convolution and max-pooling](cnn_cifar10_huggingface_output/03_numpy_convolution_maxpooling.png)

**Effect of kernel size, stride and padding**

![Kernel size, stride and padding](cnn_cifar10_huggingface_output/04_kernel_stride_padding.png)

**Training and validation curves**

![CNN training curves](cnn_cifar10_huggingface_output/05_training_curves.png)

**Predictions on test images**

![CNN test predictions](cnn_cifar10_huggingface_output/06_test_predictions.png)

---

## Program 8: Residual Connections, Transfer Learning, Feature Maps and Grad-CAM on CIFAR-10

**File:** [`residual_cnn_transfer_gradcam.py`](residual_cnn_transfer_gradcam.py)

```bash
pip install numpy matplotlib torch torchvision datasets pillow
python residual_cnn_transfer_gradcam.py
```

### Output

**Console output**

![Program 8 console output](residual_cnn_transfer_gradcam_output/01_console_output.png)

**Data augmentation**

![Data augmentation](residual_cnn_transfer_gradcam_output/02_data_augmentation.png)

**Plain CNN vs residual CNN**

![Plain vs residual CNN](residual_cnn_transfer_gradcam_output/03_plain_vs_residual_cnn.png)

**Frozen vs fine-tuned MobileNetV2**

![Frozen vs fine-tuned MobileNetV2](residual_cnn_transfer_gradcam_output/04_frozen_vs_finetuned_mobilenetv2.png)

**Residual CNN feature maps**

![Residual CNN feature maps](residual_cnn_transfer_gradcam_output/05_residual_cnn_feature_maps.png)

**Grad-CAM explanations**

![Grad-CAM](residual_cnn_transfer_gradcam_output/06_grad_cam.png)

---

## Program 11: AG News Multi-Kernel 1D CNN, Mean-Pooling Baseline and Character-Word Fusion

**File:** [`ag_news_multikernel_cnn.py`](ag_news_multikernel_cnn.py)

```bash
pip install tensorflow tensorflow-datasets matplotlib
python ag_news_multikernel_cnn.py
```

### Output

**Console output**

![Program 11 console output](ag_news_multikernel_cnn_output/01_console_output.png)

**Ablation study (test accuracy)**

![AG News ablation study](ag_news_multikernel_cnn_output/02_ablation_study.png)

**Validation accuracy per epoch**

![AG News accuracy curves](ag_news_multikernel_cnn_output/03_accuracy_curves.png)

---

## Program 12: NumPy Vanilla RNN, BPTT, Numerical Gradient Check and Hidden States

**File:** [`numpy_rnn_bptt_mfcc.py`](numpy_rnn_bptt_mfcc.py)

```bash
pip install numpy matplotlib
python numpy_rnn_bptt_mfcc.py
# Optional, with prepared MFCC features of spoken digits:
python numpy_rnn_bptt_mfcc.py --mfcc_npz prepared_mfcc.npz
```

### Output

**Console output**

![Program 12 console output](numpy_rnn_bptt_mfcc_output/01_console_output.png)

**RNN hidden-state evolution**

![RNN hidden-state evolution](numpy_rnn_bptt_mfcc_output/02_rnn_hidden_state_evolution.png)

---

## Technologies Used

- Python
- NumPy
- Matplotlib
- PyTorch and torchvision
- Hugging Face `datasets` and `huggingface_hub`
- TensorFlow, Keras and TensorFlow Datasets

## Author

Aadvik Tripathi
