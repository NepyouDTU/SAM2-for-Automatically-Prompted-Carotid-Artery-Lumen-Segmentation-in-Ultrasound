# Reproducing the Experiments

This document gives the intended order for recreating the CUBS experiments. The clinical dataset is not included.

## 1. Install Dependencies

From the notebook directory:

```bash
cd sam2-main/notebooks
pip install -r requirements.txt
pip install segmentation-models-pytorch
```

The requirements file installs the local SAM2 package with `-e ..`.

## 2. Add SAM2 Base Checkpoints

Download the SAM2.1 checkpoints separately and place them in:

```text
sam2-main/checkpoints/
```

Expected filenames used by the notebooks:

```text
sam2.1_hiera_tiny.pt
sam2.1_hiera_small.pt
sam2.1_hiera_base_plus.pt
sam2.1_hiera_large.pt
```

The checkpoints are not committed to Git because they are large external model files.

## 3. Confirm Data Layout

The included CUBS data should be present as:

```text
sam2-main/notebooks/images/CUBS_SORTED/
sam2-main/notebooks/SEGMENTATIONS/masks_png/
sam2-main/notebooks/SEGMENTATIONS/manual_segmentations/
sam2-main/notebooks/SEGMENTATIONS/Manual_A1/
sam2-main/notebooks/train_csv/
```

The fixed split used for most experiments is:

```text
train_csv/train_80.csv
train_csv/val_10.csv
train_csv/test_10.csv
```

## 4. Run SAM2 Experiments

Open:

```text
sam2-main/notebooks/Fine_tuneing_models_UPDATED.ipynb
```

Run the setup/helper cells first. The most relevant sections are:

- training helpers
- evaluation metrics
- automatic crop and prompt-generation helpers
- SAM2 model-size training/evaluation blocks
- 10-seed repeated runs
- split robustness
- statistical comparison cells

Generated SAM2 outputs are written to:

```text
sam2-main/notebooks/model_runs/
```

## 5. Run U-Net Experiments

Open:

```text
Monai_and_UNet/UNET_round1.ipynb
```

Run the setup cells and then the relevant U-Net sections:

- original full-image U-Net pipeline
- 10-seed scratch U-Net
- ImageNet-pretrained ResNet34 encoder U-Net
- middle-80 test-set re-evaluation

Generated U-Net checkpoints are usually written to:

```text
Models_trained/
```

This folder is not included in Git.

## 6. Verify Results Without Retraining

Lightweight summary CSVs are included in:

```text
results_summaries/
```

These are intended for checking reported tables/statistics without committing full checkpoints or full model-run folders.

## Notes

- SAM2 Base+ may appear in folder names as `medium_10seed_xcols_80_raw_IoU`.
- Final U-Net comparisons should use the middle-80 re-evaluation results, because the U-Net validation pipeline also used the middle 80% of gold-positive x-columns.
- Clinical data are intentionally excluded.

