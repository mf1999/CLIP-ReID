# CLIP-ReID Data Status

## Current Dataset (Minimal 10-Vessel Smoke Test)

Your CLIP-ReID training dataset is a minimal smoke test with just 10 vessels for fast validation:

### Data Breakdown
- **Training images**: 474 (from top 10 train vessels)
- **Query images**: 20 (from top 10 query vessels)
- **Gallery images**: 484 (from top 10 gallery vessels)
- **Total**: 978 images
- **Vessels**: 10 unique vessels per split (different IDs across splits)

### Location
Minimal test subset copied from:
```
VesselReID_Dataset/normal_split/
    train/      →  CLIP-ReID/data/VesselReID/normal_split/train/ (474 imgs)
    query/      →  CLIP-ReID/data/VesselReID/normal_split/query/ (20 imgs)
    gallery/    →  CLIP-ReID/data/VesselReID/normal_split/gallery/ (484 imgs)
```

Note: Train/Query/Gallery splits have different vessel IDs (standard ReID protocol)

## How to Update Data

As you download more images to VesselReID_Dataset, re-sync them with:

```bash
cd CLIP-ReID
bash sync_data.sh
```

This will:
1. Clear old data from CLIP-ReID
2. Copy fresh images from VesselReID_Dataset/normal_split/
3. Display updated statistics

## Vessel Distribution

The dataset contains multiple vessel IDs distributed across train/query/gallery splits:
- **Train vessels**: ~393 unique IDs
- **Query vessels**: ~397 unique IDs  
- **Gallery vessels**: ~397 unique IDs

Note: Train/query/gallery have different vessel IDs (standard ReID split strategy)

## Training with This Data

The data is ready for immediate training:

```bash
# Quick validation (1 epoch)
python train.py --config_file configs/vessel/cnn_base.yml SOLVER.MAX_EPOCHS 1

# Full training
python train.py --config_file configs/vessel/cnn_base.yml
python train.py --config_file configs/vessel/vit_base.yml
```

## Scaling Up to Full Dataset

When ready for full training (after download completes):

1. Update `sync_data.sh` to copy all vessels instead of just top 10
2. Or manually copy all images:
   ```bash
   cp VesselReID_Dataset/normal_split/train/*.jpg CLIP-ReID/data/VesselReID/normal_split/train/
   cp VesselReID_Dataset/normal_split/query/*.jpg CLIP-ReID/data/VesselReID/normal_split/query/
   cp VesselReID_Dataset/normal_split/gallery/*.jpg CLIP-ReID/data/VesselReID/normal_split/gallery/
   ```

Full dataset will have:
- ~3,200 training images (396 vessels)
- ~480 query images (398 vessels)
- ~2,800 gallery images (399 vessels)

## No Manual Configuration Needed

The training script automatically:
- Counts unique vessel IDs in train set
- Extracts camera IDs from image names
- Detects sequence/view IDs
- Computes proper class weights
- Handles any dataset size

Just swap data and re-train!
