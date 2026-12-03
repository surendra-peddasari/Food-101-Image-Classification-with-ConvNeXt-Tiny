# Food-101 Image Classification with ConvNeXt-Tiny

A PyTorch project that classifies food photos into 101 categories using a fine-tuned, ImageNet-pretrained ConvNeXt-Tiny model. The complete notebook, requirements, visualizations, and project guide are inside the named project folder.

**Main notebook:** [Open the step-by-step notebook](Food-101-Image-Classification-with-ConvNeXt-Tiny/scripts/101-Food_Classes.ipynb).

## Repository layout

```text
.
├── README.md
├── .gitignore
└── Food-101-Image-Classification-with-ConvNeXt-Tiny/
    ├── scripts/
    │   └── 101-Food_Classes.ipynb
    ├── PROJECT_GUIDE.md
    ├── requirements.txt
    ├── Dataset/       # Download and extract locally; not committed
    ├── images/        # Galleries and evaluation visualizations
    └── outputs/       # Indexes, split metadata, metrics, and local model/cache
```

## Results

The best validation checkpoint was selected at epoch 17. On this project's held-out test split, it achieved **84.81% top-1 accuracy**, **95.48% top-5 accuracy**, and **1.3134 test loss**. The best validation accuracy was **84.77%**.

![Test prediction examples](Food-101-Image-Classification-with-ConvNeXt-Tiny/images/test_prediction_gallery.png)

## Dataset

Download the [Food-101 dataset ZIP](https://d3ilbtxij3aepc.cloudfront.net/projects/CNN-PROJECT-1-6/food-101.zip), extract it, and place the 101 class folders inside the project's `Dataset/` directory. See the [Project Guide](Food-101-Image-Classification-with-ConvNeXt-Tiny/PROJECT_GUIDE.md) for the expected structure and full workflow.

The official Food-101 split lists were not present in the project copy. A custom duplicate-aware split was created: 70,700 train images, 5,050 validation images, and 25,250 test images. Therefore, these results are not directly comparable with published scores using the official split.

## Quick start

1. Install Python 3.13.5 and a compatible NVIDIA CUDA environment, or use the PyTorch build suited to your machine.
2. Create and activate a virtual environment.
3. Install packages from `Food-101-Image-Classification-with-ConvNeXt-Tiny/requirements.txt`.
4. Download/extract the dataset into `Food-101-Image-Classification-with-ConvNeXt-Tiny/Dataset/`.
5. Open `scripts/101-Food_Classes.ipynb` with the project folder as the Jupyter working directory and run its cells in order.

The notebook creates a roughly **19.9 GB** image cache. It may also download pretrained ImageNet weights on the first model setup. More setup details are in the [Project Guide](Food-101-Image-Classification-with-ConvNeXt-Tiny/PROJECT_GUIDE.md).

## Large-file note

The dataset, 19.9 GB cache, and 335 MB trained checkpoint are excluded from normal Git commits. The checkpoint can be shared using Git LFS or a release asset; the dataset can be downloaded from the link above.
