# CUBS Data Layout

The repository includes the CUBS data needed to reproduce the non-clinical experiments.

## Included Folders

```text
images/CUBS_SORTED/
SEGMENTATIONS/masks_png/
SEGMENTATIONS/manual_segmentations/
SEGMENTATIONS/Manual_A1/
train_csv/
```

## Split CSVs

The primary fixed split is:

```text
train_csv/train_80.csv
train_csv/val_10.csv
train_csv/test_10.csv
```

The CSVs contain relative paths such as:

```text
images/CUBS_SORTED/clin_0001_L.tiff
SEGMENTATIONS/masks_png/clin_0001_L.png
```

## Excluded Data

Clinical data are intentionally excluded and should not be uploaded to this repository.

