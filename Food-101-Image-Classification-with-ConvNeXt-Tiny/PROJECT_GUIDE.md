# Project Guide

This guide explains how to set up, run, and interpret the Food-101 image-classification notebook.

## Project layout

```text
repository root/
├── README.md
├── .gitignore
└── Food-101-Image-Classification-with-ConvNeXt-Tiny/
    ├── scripts/
    │   └── 101-Food_Classes.ipynb # Main, step-by-step workflow
    ├── Dataset/               # Local source photos; not committed
    ├── images/                # Generated galleries and graphs
    ├── outputs/               # Indexes, splits, cache, model, and metrics
    ├── PROJECT_GUIDE.md
    └── requirements.txt
```

## Requirements and hardware

The tested environment was Python 3.13.5, PyTorch 2.9.1, torchvision 0.24.1, CUDA 12.6, and an NVIDIA GeForce RTX 3050 Laptop GPU with 4.29 GB reported memory. Exact package versions are listed in `requirements.txt`.

The image cache requires about **19.9 GB** of free disk space; the notebook's cache cell requires that amount plus 5 GB free. The original dataset and other outputs require additional space. GPU training is strongly recommended; CPU training will be very slow.

### Windows PowerShell setup

```powershell
cd C:\path\to\101_Food_Classes
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a CPU-only computer or a different CUDA build, install the matching PyTorch/torchvision packages from the official PyTorch installation selector and adjust the CUDA-specific lines in `requirements.txt`.

## Dataset preparation

Place images in one subfolder per class:

```text
Dataset/
├── apple_pie/
│   ├── 1005649.jpg
│   └── ...
├── baby_back_ribs/
│   └── ...
└── ...                       # 101 class folders total
```

Open Jupyter with this project folder as its working directory. The notebook setup cell sets `PROJECT` to the current working directory and derives `Dataset`, `outputs`, and `images` paths from it. Keep class folder names consistent because those names become model labels.

This project copy contained 101,000 JPEG images, exactly 1,000 in each class. The official Food-101 train/test lists were absent, so the notebook generated a custom split. Re-run the inspection and splitting steps if you replace or change the dataset.

Download the archive from [this Food-101 dataset ZIP](https://d3ilbtxij3aepc.cloudfront.net/projects/CNN-PROJECT-1-6/food-101.zip). After extracting it, arrange the 101 class folders under `Dataset/`. Confirm the folder structure matches the example above before running the notebook.

## Notebook workflow: run cells in order

Open `scripts/101-Food_Classes.ipynb` in Jupyter or VS Code and execute the cells from top to bottom. Markdown cells explain what each stage does and how to interpret its results.

### Dataset inspection

1. **Step 0 — Environment/GPU:** checks Python, required libraries, PyTorch, and CUDA visibility.
2. **Step 1 — Locate data:** finds the class-folder root and counts images.
3. **Step 2 — Balance and index:** verifies 101 balanced classes, searches for official split lists, and writes `outputs/index.csv`.
4. **Step 3 — Image integrity:** fully decodes all images and records sizes, modes, and EXIF information in `outputs/image_info.csv`.
5. **Steps 4a and 4b — Galleries:** visually inspect samples from every class and unusual images; this also helps reveal ambiguous or incorrect labels.
6. **Step 5 — Shortcut/statistics check:** measures simple color, brightness, sharpness, border, and file properties, then checks how well these features predict class labels.
7. **Step 6 — Duplicate search:** computes exact hashes and 256-bit perceptual hashes, compares image pairs, and saves duplicate results. Pairwise comparison is computationally intensive.

### Split, cache, and model preparation

8. **Step 7 — Train/validation/test split:** groups detected near-duplicates and keeps each group within a single split. The saved split has 70,700 training, 5,050 validation, and 25,250 test images. Conflicting-label duplicate groups are assigned to training.
9. **Step 8 — Image cache:** stores all images as 256 × 256 RGB arrays in `outputs/cache_256.npy` (about 19.9 GB). Non-square images are stretched to a square. The cache speeds training but is reproducible from the source photos.
10. **Step 9 — Speed and memory benchmark:** benchmarks augmentation plus EfficientNet-B0 and ConvNeXt-Tiny speed/memory using random weights. This is not an accuracy comparison.
11. **Step 10 — Pretrained model setup:** loads ImageNet-pretrained ConvNeXt-Tiny, replaces its classifier with a 101-class layer, and checks a batch's dimensions and GPU use.

### Train and evaluate

12. **Step 11 — First epoch:** trains once over the training split and reports training and validation metrics.
13. **Step 12 — Fine-tune to epoch 10:** continues training, validates after each epoch, lowers the learning rate, and saves the best validation checkpoint.
14. **Step 13 — Continue with early stopping:** trains for up to 15 additional epochs and stops after five consecutive epochs without a new best validation accuracy. In the recorded run, training stopped at epoch 22; epoch 17 remained the best checkpoint.
15. **Step 14 — Test evaluation:** loads the best checkpoint and evaluates the held-out test set once, reporting loss, top-1/top-5 accuracy, and per-class precision, recall, and F1.
16. **Step 15 — Test examples:** shows 12 correct and 12 incorrect examples with true label, prediction, and confidence.
17. **Step 16 — Single-image inference:** demonstrates top-five predictions for an image. Set `image_path` to another local image to try your own photo.
18. **Step 17 — Metric figures:** generates separate summary-metric, per-class precision/recall/F1, and normalized confusion-matrix images under `images/`.

Each epoch took about 12 minutes on the recorded GPU; actual time varies with machine load and disk speed. Progress bars display batch-level progress.

## Metric interpretation

- **Top-1 accuracy:** proportion of images where the model's first choice is correct.
- **Top-5 accuracy:** proportion where the true class is among the top five predictions.
- **Precision:** of images predicted as a class, the proportion that truly belong to it.
- **Recall:** of true images in a class, the proportion correctly found.
- **F1 score:** harmonic mean of precision and recall.
- **Confusion matrix:** rows are true classes, columns are predicted classes. The graph is normalized by row; dark diagonal cells represent correct predictions, while off-diagonal cells represent confusions.
- **Prediction confidence:** softmax score for a single predicted class; it is not a measurement of overall accuracy and a confident prediction can still be wrong.

The best validation accuracy was **84.77%**; test top-1 accuracy was **84.81%** and top-5 accuracy was **95.48%**. Per-class performance varied: `edamame` was among the strongest classes, while `steak` and `filet_mignon` were challenging. Potentially ambiguous or mislabeled images limit measured accuracy.

## Important output files

| File | Purpose |
| --- | --- |
| `outputs/index.csv` | Master image/class index; later includes hashes and split details |
| `outputs/image_info.csv` | Image dimensions, modes, and integrity inspection |
| `outputs/image_stats_sample.csv` | Image properties used in shortcut checks |
| `outputs/dhash_256.npy` | Perceptual hashes for duplicate detection |
| `outputs/near_duplicate_pairs.csv` | Similar image pairs found by hashing |
| `outputs/splits.csv` | Duplicate-group and split assignment per image |
| `outputs/cache_256.npy` | Large 256 × 256 RGB image cache used in training |
| `outputs/cache_index.csv` | Cache row to image, class, label, and split mapping |
| `outputs/benchmark.csv` | Candidate model throughput and GPU memory results |
| `outputs/convnext_tiny_best.pth` | Best validation checkpoint |
| `outputs/test_class_scores.csv` | Per-class test precision, recall, and F1 |
| `images/` | Class galleries, prediction examples, and metrics figures |

For inference, the checkpoint contains the trained weights and class names; use the notebook's matching model architecture and preprocessing. To retrain, retain the cache and its corresponding index/split files, or rebuild them. If deleting `cache_256.npy`, also delete its `cache_256.done` marker before rerunning Step 8; otherwise the notebook may skip cache creation and fail to find the array.

## GitHub and sharing

The source dataset has 101,000 images, the cache is about 19.9 GB, and the checkpoint is about 335 MB. Do not add these large artifacts to an ordinary Git commit. Keep the dataset/cache local or use dataset hosting, and use Git LFS or a GitHub release asset for the checkpoint if you need to publish it. Review notebook outputs for local paths or private information before sharing.

## Limitations and reproducibility

The custom split is not the official Food-101 split, so published benchmark comparisons are not direct. The split prevents detected near-duplicates crossing sets, but images from the same scene or source may still be similar. Results can vary with GPU/CUDA versions, nondeterministic kernels, and random augmentation. Treat the score as an estimate for this dataset copy and split.
