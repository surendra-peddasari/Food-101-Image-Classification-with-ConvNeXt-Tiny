# Food-101 Image Classification with ConvNeXt-Tiny

A complete PyTorch computer-vision project for classifying food photographs into 101 categories. The notebook takes the project from environment and dataset checks through duplicate-aware splitting, exploratory analysis, caching, pretrained-model fine-tuning, held-out evaluation, error visualization, and single-image prediction.

## Project goals

- Inspect a 101-class image dataset for class balance, damaged files, unusual images, and possible shortcuts.
- Prevent detected exact and near-duplicate images from crossing data-split boundaries.
- Fine-tune an ImageNet-pretrained ConvNeXt-Tiny model for food recognition.
- Measure overall and per-class performance, inspect errors, and demonstrate predictions on individual images.

## Dataset

The notebook expects a `Dataset/` directory containing 101 class subdirectories, one per food label. Each class folder contains its images. In this project the dataset had **101,000 JPEG files**, exactly **1,000 per class**.

Download the dataset archive here: [Food-101 dataset ZIP](https://d3ilbtxij3aepc.cloudfront.net/projects/CNN-PROJECT-1-6/food-101.zip). Extract it and place the 101 class folders inside `Dataset/` as described in the [Project Guide](PROJECT_GUIDE.md).

The official Food-101 train/test list files were not present. The notebook therefore created a project-specific split:

| Split | Images | Images per class |
| --- | ---: | ---: |
| Train | 70,700 | 700 |
| Validation | 5,050 | 50 |
| Test | 25,250 | 250 |

Exact and perceptual hashes were used to identify duplicate groups. Whole groups were assigned to one split, and three groups with conflicting labels were kept in training. This reduces duplicate leakage, but does not eliminate all similarity between images, and the dataset may contain ambiguous or incorrect labels.

**Evaluation limitation:** results are measured on this project-specific split. They are not directly comparable to published Food-101 benchmark results that use the official split.

## Workflow

The notebook documents each stage and its findings:

1. Check Python libraries, PyTorch, and GPU visibility.
2. Locate the dataset and count classes and images.
3. Check class balance and search for official split lists; build an image index.
4. Decode all images and inspect size, color mode, file integrity, and orientation.
5. Review class galleries and unusual samples; inspect label quality visually.
6. Measure basic image statistics and test whether simple file or color features provide shortcuts.
7. Detect exact and near-duplicate images using hashes.
8. Create train, validation, and test splits without separating detected duplicate groups.
9. Cache images at 256 × 256 for repeated training reads.
10. Benchmark GPU augmentation and candidate model speed/memory.
11. Load pretrained ConvNeXt-Tiny and check a training batch.
12. Train with augmentation and evaluate each epoch on validation data.
13. Continue fine-tuning with a learning-rate schedule and early stopping; preserve the best validation checkpoint.
14. Evaluate the selected checkpoint on the held-out test split and calculate per-class scores.
15. Visualize correct and incorrect test predictions.
16. Run top-five predictions on a single image.
17. Plot overall metrics, per-class precision/recall/F1, and a normalized confusion matrix.

See [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for setup and step-by-step instructions.

## Model and training configuration

- **Architecture:** ConvNeXt-Tiny, initialized with ImageNet pretrained weights.
- **Output classes:** 101.
- **Batch size:** 32.
- **Model input:** 224 × 224 RGB. The complete image is first resized to a 256 × 256 cache; this stretches non-square images to a square.
- **Training augmentation:** random crop, horizontal flip, and brightness, contrast, and saturation jitter.
- **Optimization:** AdamW, label-smoothed cross-entropy, mixed-precision CUDA training, and cosine learning-rate schedules.
- **Checkpoint selection:** best validation accuracy, with early stopping after five epochs without improvement.
- **Hardware used:** NVIDIA GeForce RTX 3050 Laptop GPU with 4.29 GB reported memory.

## Results

The best validation checkpoint was from **epoch 17**. Training stopped at epoch 22 after validation accuracy did not improve for five consecutive epochs.

| Metric | Result |
| --- | ---: |
| Best validation accuracy | 84.77% |
| Test top-1 accuracy | 84.81% |
| Test top-5 accuracy | 95.48% |
| Test loss | 1.3134 |

Performance varied by class. The model did well on classes such as `edamame` and `spaghetti_carbonara`; visually similar categories such as `steak` and `filet_mignon` were harder. See `outputs/test_class_scores.csv` and the prediction galleries for per-class detail and examples.

## Repository contents

```text
101_Food_Classes/
├── 101-Food_Classes.ipynb     # Main, step-by-step notebook
├── Dataset/                   # Local source images; do not commit the full dataset
├── images/                    # Galleries and generated visualizations
├── outputs/                   # Indexes, splits, metrics, cache, and model checkpoint
├── README.md
├── PROJECT_GUIDE.md
└── requirements.txt
```

## Environment and quick start

The tested environment used Python 3.13.5, PyTorch 2.9.1, torchvision 0.24.1, and CUDA 12.6. Install the pinned dependencies with:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Then open `101-Food_Classes.ipynb` with the project folder as the Jupyter working directory and run the cells in order. The notebook sets `PROJECT` from the current working directory. It may download ImageNet weights the first time the model is initialized.

## Storage and GitHub notes

The generated `outputs/cache_256.npy` is about **19.9 GB**. The dataset contains 101,000 source images. The model checkpoint `outputs/convnext_tiny_best.pth` is about **335 MB**. These are not suitable for ordinary Git commits; keep the dataset and cache local or use external dataset storage, and publish the checkpoint through Git LFS or a GitHub release asset if needed. The notebook and summary artifacts can be committed separately.
