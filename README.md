# Food-101 Image Classification with ConvNeXt-Tiny

A complete computer-vision project that classifies food photographs into **101 food categories**. It uses PyTorch and an ImageNet-pretrained ConvNeXt-Tiny model, and documents the full process from inspecting the image collection through training, test evaluation, error analysis, and prediction on a new image.

**Main notebook:** [Open the step-by-step Jupyter notebook](Food-101-Image-Classification-with-ConvNeXt-Tiny/scripts/101-Food_Classes.ipynb)  
**Detailed setup and run instructions:** [Project Guide](Food-101-Image-Classification-with-ConvNeXt-Tiny/PROJECT_GUIDE.md)

## Project overview

The objective is to train a model that recognizes the dish shown in a photograph, measure how well it generalizes to images it did not train on, and make its predictions understandable through class-level scores, a confusion matrix, and example images.

The project covers:

- dataset structure, class balance, image integrity, and visual inspection
- image statistics and checks for simple dataset shortcuts
- exact and near-duplicate detection before splitting
- a reproducible train/validation/test split
- cached image preprocessing and GPU augmentation
- pretrained ConvNeXt-Tiny fine-tuning with validation-based checkpoint selection
- overall and per-class test metrics, confusion matrix, and visual error analysis
- top-five predictions for a single food image

## Dataset

The project uses a collection of **101,000 JPEG images** in **101 class folders**, with exactly **1,000 images per class**. The archive supplied for this project can be downloaded here: [Food-101 dataset ZIP](https://d3ilbtxij3aepc.cloudfront.net/projects/CNN-PROJECT-1-6/food-101.zip).

After extracting the ZIP, arrange the class directories like this:

```text
Food-101-Image-Classification-with-ConvNeXt-Tiny/
└── Dataset/
    ├── apple_pie/
    │   ├── 1005649.jpg
    │   └── ...
    ├── baby_back_ribs/
    │   └── ...
    └── ...                         # 101 class folders total
```

The source copy did not include the official Food-101 train/test list files. The notebook therefore generated a **project-specific, class-balanced split**:

| Split | Images | Per class |
| --- | ---: | ---: |
| Training | 70,700 | 700 |
| Validation | 5,050 | 50 |
| Test | 25,250 | 250 |

Exact file hashes and 256-bit perceptual hashes were used to find identical and near-identical images. Groups of near-duplicates were assigned wholly to one split. Three groups with conflicting class labels were kept in the training split. This reduces detected duplicate leakage, but does not guarantee that visually related photos from the same source are separated.

### Dataset observations and data quality

- The class distribution is balanced, so class weighting or resampling was not needed.
- All 101,000 images could be decoded. Most were RGB; three were grayscale and were converted to RGB for model input.
- Visual galleries showed substantial variation in lighting, viewpoint, background, plate, and portion size. A small sample also contained likely ambiguous or mislabeled photos.
- In the balanced shortcut check, file information alone reached 1.40% accuracy, color/brightness features 2.65%, and all measured simple statistics combined 4.48%, against 0.99% chance. The model therefore needs to learn meaningful visual patterns beyond basic file properties.
- Near-duplicate search found 125 multi-image groups involving 253 images (0.25% of the dataset); three groups spanned conflicting labels.

**Evaluation limitation:** because the official split lists were unavailable, these scores describe this project-specific split and should not be compared directly with published results measured on the official Food-101 split. The dataset may also contain ambiguous or incorrect labels.

## Notebook workflow

The notebook is organized into numbered steps. Run the code cells from top to bottom; the Markdown cells explain what each step does and how to read its output.

| Step | Work performed |
| --- | --- |
| 0 | Check Python, required packages, PyTorch, and CUDA/GPU availability. |
| 1 | Locate the dataset root and count class folders and images. |
| 2 | Check class balance, search for official split files, build an image index, and save a class-count chart. |
| 3 | Fully decode images and inspect integrity, dimensions, color modes, file sizes, and EXIF orientation. |
| 4a | Show a sample image from every class and inspect unusual images. |
| 4b | Build larger per-class galleries to review image variety and possible label noise. |
| 5 | Measure brightness, color, contrast, sharpness, borders, and file properties; test whether simple properties predict labels. |
| 6 | Find exact duplicates and perceptual near-duplicates by comparing 256-bit image hashes. |
| 7 | Assign duplicate groups to train/validation/test without splitting detected near-duplicates across sets. |
| 8 | Resize and cache images at 256 × 256 RGB for faster training. |
| 9 | Benchmark GPU augmentation and training speed/memory for EfficientNet-B0 and ConvNeXt-Tiny. The benchmark uses random weights; it measures speed, not accuracy. |
| 10 | Load pretrained ConvNeXt-Tiny, replace its final layer with 101 outputs, and check one training batch. |
| 11 | Train the first epoch and evaluate on the validation split. |
| 12 | Continue training through epoch 10, lower the learning rate gradually, and save the best validation checkpoint. |
| 13 | Continue fine-tuning for up to 15 further epochs and stop after five epochs without a new best validation accuracy. |
| 14 | Evaluate the best validation checkpoint once on the held-out test set; report top-1/top-5 accuracy, loss, and per-class precision, recall, and F1. |
| 15 | Display correctly and incorrectly classified test images with true label, predicted label, and confidence. |
| 16 | Demonstrate top-five predictions for one image; change the image path to try another photo. |
| 17 | Generate separate graphs for summary metrics, per-class precision/recall/F1, and the normalized confusion matrix. |

## Model and training approach

- **Architecture:** ConvNeXt-Tiny from `torchvision.models`.
- **Initialization:** pretrained ImageNet weights (`ConvNeXt_Tiny_Weights.IMAGENET1K_V1`).
- **Classifier:** replaced the pretrained output layer with a 101-class linear layer.
- **Model input:** 224 × 224 RGB. Images are first cached at 256 × 256; each full image is resized to a square, so non-square images are stretched rather than cropped at cache time.
- **Training batch:** 32 images, chosen from GPU speed and memory benchmarks for a 4.29 GB RTX 3050 Laptop GPU.
- **Augmentation:** random resized crop, horizontal flip, and randomized brightness, contrast, and saturation.
- **Optimization and regularization:** AdamW, weight decay, label-smoothed cross-entropy, mixed-precision CUDA training, and cosine learning-rate schedules.
- **Checkpoint selection:** best validation accuracy, with early stopping after five consecutive epochs without improvement.

The cache is about **19.9 GB**. It avoids decoding every JPEG on every epoch, but requires substantial free disk space. On the tested GPU, a full epoch took roughly 11–12 minutes; timing varies with hardware load and disk speed.

## Results

The model reached its best validation accuracy at **epoch 17**. Training stopped at epoch 22 after validation accuracy failed to improve for five consecutive epochs.

| Metric | Result |
| --- | ---: |
| Best checkpoint epoch | 17 |
| Best validation accuracy | 84.77% |
| Test top-1 accuracy | 84.81% |
| Test top-5 accuracy | 95.48% |
| Test loss | 1.3134 |
| Macro precision | about 84.9% |
| Macro recall | about 84.8% |
| Macro F1 | about 84.8% |

Top-1 accuracy counts a prediction as correct when the model's first choice is right. Top-5 accuracy counts it as correct when the true class appears among its five highest-scored classes. The test accuracy being close to validation accuracy is a useful consistency check for this split.

### Class-level performance

Some categories were much easier to identify than others. The lowest-recall test classes included:

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| steak | 54.3% | 55.2% | 54.8% |
| filet_mignon | 66.2% | 63.6% | 64.9% |
| chocolate_mousse | 65.0% | 66.0% | 65.5% |
| foie_gras | 69.0% | 66.8% | 67.9% |
| ravioli | 68.1% | 70.0% | 69.0% |

High-recall classes included `edamame` (98.8%), `spaghetti_carbonara` (96.8%), `hot_and_sour_soup` (95.2%), and `pho` (95.2%). Steak cuts and visually similar desserts are harder to distinguish from one photograph.

### Visual results

The repository contains example predictions and test metrics. The confusion matrix is normalized by true class: rows are true labels, columns are predictions, the diagonal represents correct predictions, and off-diagonal cells show confusions.

![Correct and incorrect test predictions](Food-101-Image-Classification-with-ConvNeXt-Tiny/images/test_prediction_gallery.png)

![Test-set summary metrics](Food-101-Image-Classification-with-ConvNeXt-Tiny/images/test_summary_metrics.png)

![Per-class precision, recall, and F1](Food-101-Image-Classification-with-ConvNeXt-Tiny/images/per_class_precision_recall_f1.png)

![Normalized confusion matrix](Food-101-Image-Classification-with-ConvNeXt-Tiny/images/test_confusion_matrix.png)

## Understanding the metrics and predictions

- **Precision** answers: when the model predicts a class, how often is it correct?
- **Recall** answers: of all test images belonging to a class, how many did the model find?
- **F1 score** is the harmonic mean of precision and recall.
- **Macro averages** give each class equal weight. **Weighted averages** weight classes by their number of test examples. The split is balanced, so macro and weighted scores are similar.
- **Confusion matrix:** each row is normalized to percentages, so a diagonal value is the fraction of that true class correctly classified.
- **Single-image confidence** is the softmax score for a predicted class. It is not the model's accuracy and a high-confidence prediction may still be wrong.

## Repository structure

```text
.
├── README.md                       # This project overview
├── .gitignore
└── Food-101-Image-Classification-with-ConvNeXt-Tiny/
    ├── scripts/
    │   └── 101-Food_Classes.ipynb   # Main step-by-step notebook
    ├── PROJECT_GUIDE.md             # Detailed setup and execution guide
    ├── requirements.txt             # Tested package versions
    ├── Dataset/                     # Download locally; not committed
    ├── images/                      # Galleries and metric visualizations
    └── outputs/                     # Metadata, split files, and metrics
```

Important outputs include `outputs/index.csv` (image/class index), `outputs/image_info.csv` (image inspection), `outputs/near_duplicate_pairs.csv` (similar image pairs), `outputs/splits.csv` (split assignments), `outputs/benchmark.csv` (speed benchmarks), and `outputs/test_class_scores.csv` (per-class test metrics).

## Setup and run

The tested environment used Python 3.13.5, PyTorch 2.9.1, torchvision 0.24.1, CUDA 12.6, NumPy 2.2.6, pandas 2.3.3, Matplotlib 3.10.8, Pillow 12.0.0, scikit-learn 1.8.0, SciPy 1.16.3, and tqdm 4.67.1. Versions are pinned in the project's `requirements.txt`.

On Windows PowerShell, from the repository root:

```powershell
cd Food-101-Image-Classification-with-ConvNeXt-Tiny
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Then download and extract the dataset into `Dataset/`. Open `scripts/101-Food_Classes.ipynb` in Jupyter or VS Code and run cells in order. The notebook supports a Jupyter working directory at either the project root or its `scripts/` folder. The first model setup may download pretrained ImageNet weights.

See [PROJECT_GUIDE.md](Food-101-Image-Classification-with-ConvNeXt-Tiny/PROJECT_GUIDE.md) for detailed steps, disk-space requirements, generated-file descriptions, and reproducibility notes.

## Limitations

- The official Food-101 split lists were unavailable, so results are specific to this custom split and not directly comparable to official benchmark scores.
- Near-duplicate detection only finds duplicates within the chosen perceptual-hash threshold; images from the same source can remain across splits.
- Some images may be ambiguous or mislabeled. The test split itself may contain noisy labels.
- Training accuracy rose to 98.63% while validation accuracy stopped around 84.8%, showing a generalization gap. Early stopping selected the best validation checkpoint rather than the final epoch.
- Image stretching and the 224 × 224 input size can remove or distort useful detail.
- The test set was used for final reporting, not for choosing the best training epoch. Any future model changes should be selected using validation data.

## Large files and GitHub

The 101,000 source images and the 19.9 GB generated cache are excluded from normal Git commits. The trained checkpoint is about 335 MB and is also excluded because it exceeds GitHub's regular per-file upload limit. Download the dataset from the link above; recreate the cache and checkpoint by running the notebook. If publishing the model weights is needed, use Git LFS or a release asset.
