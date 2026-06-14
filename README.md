# CUBS Lumen Segmentation Experiments

This repository contains the code used for carotid ultrasound lumen segmentation experiments with fine-tuned SAM2 models and U-Net baselines. The main work is contained in two notebooks:

- `sam2-main/notebooks/Fine_tuneing_models_UPDATED.ipynb`
- `Monai_and_UNet/UNET_round1.ipynb`

The notebooks cover data preparation, automatic prompt generation, SAM2 fine-tuning, U-Net training, repeated-seed evaluation, test-set analysis, and statistical comparison of model variants.

## Project Structure

```text
Bachelors/
├── sam2-main/
│   ├── checkpoints/                         # SAM2 pretrained checkpoints, not included by default
│   └── notebooks/
│       ├── Fine_tuneing_models_UPDATED.ipynb
│       ├── requirements.txt
│       ├── train_csv/
│       │   ├── train_80.csv
│       │   ├── val_10.csv
│       │   └── test_10.csv
│       ├── images/                          # CUBS image folders
│       ├── SEGMENTATIONS/                   # Manual masks
│       └── model_runs/                      # Generated experiment outputs
├── Monai_and_UNet/
│   └── UNET_round1.ipynb
└── Models_trained/                          # Saved U-Net checkpoints and result CSVs
```

Large generated files such as model checkpoints, datasets, and result folders are expected to be excluded from Git unless intentionally released separately.

## Main Notebook: `Fine_tuneing_models_UPDATED.ipynb`

This notebook contains the main SAM2 experiment pipeline.

### Core Functions

The notebook defines reusable helper functions for:

- resolving image and mask paths from CSV records
- cropping ultrasound images to remove black frame and border text
- detecting the lumen region automatically
- placing positive SAM2 prompt points inside the detected lumen
- restoring cropped predictions back to the original image canvas
- computing segmentation metrics
- restricting evaluation to gold-positive x-columns
- training and validating SAM2 models
- early stopping and checkpoint saving

### SAM2 Training

The notebook fine-tunes several SAM2 variants:

- SAM2 Large
- SAM2 Base+  
  In some output folders this is named `medium`, but it corresponds to the SAM2 Base+ configuration.
- SAM2 Small
- SAM2 Tiny
- SAM2 Tiny decoder-only

The main SAM2 training setup uses:

- full CUBS train/validation/test split from `train_csv/`
- automatic cropping and prompt generation
- AdamW optimizer
- step learning-rate scheduler
- early stopping based on validation IoU
- evaluation on the held-out `test_10.csv` set

The primary repeated-seed runs use seeds:

```python
[11, 22, 33, 44, 55, 66, 77, 88, 99, 111]
```

Typical output folders are written under:

```text
sam2-main/notebooks/model_runs/
```

Important run folders include:

```text
large_10seed_xcols_80_raw_IoU/
medium_10seed_xcols_80_raw_IoU/
tiny_10seed_xcols_80_raw_IoU/
tiny_decoder_only_10seed_xcols_80_raw_IoU/
tiny_split_robustness_xcols_80_raw_IoU/
```

Each repeated-seed run saves:

- best model checkpoints
- combined training history
- per-image test results
- per-seed summaries
- aggregate summaries

### Prompt-Generation Analysis

The notebook also evaluates the automatic prompt generator. It measures whether generated SAM2 prompt points fall inside the manual gold mask and produces visual figures for:

- successful prompt placement
- edge cases
- worst prompt-placement cases
- pipeline illustrations for the thesis

### Model Comparison and Statistics

The notebook contains analysis cells for:

- fixed-checkpoint comparison
- 10-seed comparison
- image-level averaging across seeds
- normality checks with Shapiro-Wilk
- paired Student t-tests
- Wilcoxon signed-rank tests
- SAM2 size comparisons
- SAM2 vs U-Net comparisons

The preferred statistical approach used in the later analysis is:

1. evaluate every seed on the same held-out test images
2. average predictions/metrics across seeds per image
3. compare models using paired image-level tests
4. use Wilcoxon signed-rank tests when paired differences are non-normal or when a non-parametric comparison is preferred

## U-Net Notebook: `UNET_round1.ipynb`

This notebook contains the U-Net baseline experiments.

### Scratch U-Net

The original U-Net baseline uses:

- grayscale full-image input
- full manual mask target
- `BCEWithLogitsLoss`
- loss and IoU restricted to the middle 80% of gold-positive x-columns
- AdamW optimizer
- step learning-rate scheduler
- early stopping on validation IoU

The main scratch U-Net repeated-seed run is saved under:

```text
Models_trained/v3_unet_full_image_xcols_original_pipeline_10seed/
```

### ImageNet-Pretrained Encoder U-Net

The notebook also includes a U-Net with an ImageNet-pretrained ResNet34 encoder using `segmentation_models_pytorch`:

```python
smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=1,
    classes=1,
    activation=None,
)
```

The main repeated-seed run is saved under:

```text
Models_trained/v3_unet_full_image_xcols_imagenet_resnet34_10seed/
```

### Middle-80 Test Re-Evaluation

The original U-Net validation was based on the middle 80% of gold-positive x-columns. For consistency, both scratch U-Net and ImageNet-pretrained U-Net checkpoints are re-evaluated on the held-out test set using the same middle-80 x-column restriction.

The re-evaluated results are written to:

```text
sam2-main/notebooks/model_runs/unet_original_pipeline_10seed_middle80_test_eval/
sam2-main/notebooks/model_runs/unet_imagenet_resnet34_10seed_middle80_test_eval/
```

## Evaluation Metrics

The main reported metrics are:

- Dice score
- restricted IoU over gold-positive x-columns
- HD95
- normalized surface Dice
- restricted BCE

For U-Net middle-80 evaluations, the x-column region is further restricted to the central 80% of columns where the gold mask contains positive pixels.

## Installation

From the SAM2 notebook directory:

```bash
cd sam2-main/notebooks
pip install -r requirements.txt
```

The requirements file installs the local SAM2 package with:

```text
-e ..
```

Additional packages used by the ImageNet-pretrained U-Net experiments:

```bash
pip install segmentation-models-pytorch
```

The notebooks were developed with PyTorch and can run on CPU, CUDA, or Apple MPS depending on the available device. Training large SAM2 variants is computationally expensive and should preferably be run on a GPU.

## Data Requirements

The notebooks expect the following data layout:

```text
sam2-main/notebooks/images/
sam2-main/notebooks/SEGMENTATIONS/
sam2-main/notebooks/train_csv/
```

The fixed split files are:

```text
train_csv/train_80.csv
train_csv/val_10.csv
train_csv/test_10.csv
```

These CSV files contain image and mask identifiers used by the training and evaluation cells.

## Checkpoints

SAM2 base checkpoints should be placed in:

```text
sam2-main/checkpoints/
```

The notebook refers to checkpoints such as:

```text
sam2.1_hiera_tiny.pt
sam2.1_hiera_small.pt
sam2.1_hiera_base_plus.pt
sam2.1_hiera_large.pt
```

Trained model checkpoints are saved to either:

```text
sam2-main/notebooks/model_runs/
Models_trained/
```

depending on whether the experiment is a SAM2 or U-Net run.

## Reproducing the Main Experiments

1. Install dependencies.
2. Place CUBS images, masks, split CSVs, and SAM2 checkpoints in the expected folders.
3. Open `Fine_tuneing_models_UPDATED.ipynb`.
4. Run the setup/helper cells first.
5. Run the desired SAM2 training or evaluation block.
6. Open `UNET_round1.ipynb`.
7. Run the U-Net setup cells.
8. Run scratch U-Net or ImageNet-pretrained U-Net training/evaluation cells.
9. Use the statistical analysis cells in `Fine_tuneing_models_UPDATED.ipynb` to compare models.

The notebooks contain several historical and exploratory cells. For final thesis results, use the cells labelled with repeated-seed runs, middle-80 evaluation, and image-level statistical comparisons.

## Notes for GitHub Upload

Recommended files to exclude from Git:

```text
*.pt
*.pth
*.ckpt
*.zip
sam2-main/notebooks/model_runs/
Models_trained/
sam2-main/notebooks/images/
sam2-main/notebooks/SEGMENTATIONS/
sam2-main/checkpoints/
__pycache__/
.ipynb_checkpoints/
```

If result CSVs or selected figures are needed for reproducibility, consider committing only lightweight summary CSVs and final figures rather than full checkpoints and generated intermediate files.

## Citation and External Code

This project uses Meta's Segment Anything Model 2 codebase and pretrained SAM2 checkpoints. The U-Net ImageNet encoder experiments use `segmentation_models_pytorch`.

