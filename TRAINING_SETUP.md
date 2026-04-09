# CLIP-ReID Training Setup for VesselReID

## Expected Input Format

The CLIP-ReID training script expects:

1. **Configuration file**: YAML file specifying all training parameters
2. **Dataset structure**: Images organized in specific directory layout
3. **Data root directory**: Points to parent folder containing datasets

## File Structure

### Directory Layout

```
CLIP-ReID/
├── data/
│   └── VesselReID/
│       ├── normal_split/          # Standard train/query/gallery split
│       │   ├── train/             # Training images (0002_c1s1_000001_00.jpg)
│       │   ├── query/             # Query/probe images
│       │   └── gallery/           # Gallery/reference images
│       └── extra_split/           # Optional alternative splits
│           ├── train/
│           ├── query_val/
│           ├── gallery_val/
│           ├── query_test/
│           └── gallery_test/
├── configs/
│   └── vessel/
│       ├── cnn_base.yml           # CNN-based training config
│       └── vit_base.yml           # ViT-based training config
└── output/                        # Training outputs (logs, checkpoints)
```

### Image Naming Convention

Images should follow: `{vessel_id}_c{camera}s{sequence}_{frame}_{00}.jpg`

Examples:
- `0002_c1s1_000001_00.jpg` - Vessel ID 0002, Camera 1, Sequence 1, Frame 1
- `0004_c2s1_000003_00.jpg` - Vessel ID 0004, Camera 2, Sequence 1, Frame 3

The naming pattern is parsed as:
- **Vessel ID**: First number before underscore (e.g., `0002`)
- **Camera ID**: Number after 'c' (e.g., `c1` = camera 1)
- **Sequence ID**: Number after 's' (e.g., `s1` = sequence 1)
- **Frame Number**: Sequential frame number

## Training Configurations

### CNN-Based Model (ResNet50)

**Config file**: `configs/vessel/cnn_base.yml`

```bash
# Single GPU
python train.py --config_file configs/vessel/cnn_base.yml

# With custom output directory
python train.py --config_file configs/vessel/cnn_base.yml \
    OUTPUT_DIR ./output/my_experiment
```

**Key parameters**:
- Model: ResNet50 backbone
- Batch size: 32 images per batch
- Learning rate: 0.00035
- Max epochs: 120
- Image size: 256×128
- Normalization: ImageNet standard (mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225])

### ViT-Based Model (Vision Transformer B/16)

**Config file**: `configs/vessel/vit_base.yml`

```bash
# Single GPU
python train.py --config_file configs/vessel/vit_base.yml

# With custom output directory
python train.py --config_file configs/vessel/vit_base.yml \
    OUTPUT_DIR ./output/my_vit_experiment
```

**Key parameters**:
- Model: ViT-B-16 (Vision Transformer)
- Batch size: 32 images per batch
- Learning rate: 0.000005 (lower than CNN)
- Max epochs: 120
- Image size: 256×128
- Normalization: Normalized to [0.5, 0.5, 0.5] (standard for ViT)

## Dataset Requirements

The data loader `VesselReID` class (in `datasets/vesselreid.py`) expects:

1. **Root directory** (`DATASETS.ROOT_DIR`): Points to parent of `VesselReID` folder
   - Default: `./data` (so full path is `./data/VesselReID/`)

2. **Folder structure**:
   - `{ROOT_DIR}/VesselReID/normal_split/train/` - training images
   - `{ROOT_DIR}/VesselReID/normal_split/query/` - query images
   - `{ROOT_DIR}/VesselReID/normal_split/gallery/` - gallery images

3. **Statistics extracted automatically**:
   - Number of unique vessel IDs (classes)
   - Number of cameras
   - Number of sequences/views
   - Image counts per split

## Training Script Inputs

The `train.py` script expects:

```python
python train.py --config_file CONFIG_FILE [OVERRIDE_OPTIONS]
```

### Arguments:
- `--config_file`: Path to YAML config (default: `configs/person/vit_base.yml`)
- `opts`: Command-line overrides in format `KEY VALUE KEY VALUE ...`
- `--local_rank`: GPU rank for distributed training (default: 0)

### Override Examples:

```bash
# Change batch size
python train.py --config_file configs/vessel/vit_base.yml \
    SOLVER.IMS_PER_BATCH 64

# Change learning rate
python train.py --config_file configs/vessel/cnn_base.yml \
    SOLVER.BASE_LR 0.0005

# Change output directory
python train.py --config_file configs/vessel/vit_base.yml \
    OUTPUT_DIR ./results/exp1
```

## Smoke Test Setup

The `data/VesselReID/normal_split/` folder contains actual images from your VesselReID Dataset download:
- **Training images**: 3,195 images
- **Query images**: 481 images
- **Gallery images**: 2,801 images
- **Total**: 6,477 images (from your 6,458/30,590 download)

This real dataset is automatically synced and provides a complete smoke test to verify the training pipeline works without crashes. As you download more images, re-copy them to update the training dataset.

### Run Smoke Test

```bash
# Quick test with CNN (should complete quickly)
python train.py --config_file configs/vessel/cnn_base.yml \
    SOLVER.MAX_EPOCHS 1 \
    OUTPUT_DIR ./output/smoke_test_cnn

# Quick test with ViT
python train.py --config_file configs/vessel/vit_base.yml \
    SOLVER.MAX_EPOCHS 1 \
    OUTPUT_DIR ./output/smoke_test_vit
```

## Key Files Added

1. **Dataset class**: `datasets/vesselreid.py`
   - Handles VesselReID folder structure and image naming
   - Automatically parses vessel ID, camera, and sequence info
   - Registered in dataloader factory as `'vesselreid'`

2. **Config files**:
   - `configs/vessel/cnn_base.yml` - ResNet50 training config
   - `configs/vessel/vit_base.yml` - ViT-B-16 training config

3. **Data directories**: 
   - `data/VesselReID/normal_split/{train,query,gallery}/`
   - `data/VesselReID/extra_split/{train,query_val,gallery_val,query_test,gallery_test}/`
   - `output/` - for storing training outputs

## Common Issues

### Issue: "VesselReID is not available"
- **Cause**: Dataset root path incorrect or images not copied
- **Solution**: Verify `DATASETS.ROOT_DIR` points to folder containing `VesselReID/`
- Check: `CLIP-ReID/data/VesselReID/normal_split/train/` has images

### Issue: Image parsing fails
- **Cause**: Image filename doesn't match expected pattern
- **Solution**: Ensure images follow format: `{id}_c{cam}s{seq}_{frame}_{00}.jpg`

### Issue: Out of memory
- **Cause**: Batch size too large for GPU
- **Solution**: Reduce `SOLVER.IMS_PER_BATCH` in config or command line

## Training Output

Training produces:
- **Logs**: `OUTPUT_DIR/transreid_LOG.txt` - training progress
- **Checkpoints**: `OUTPUT_DIR/model_*.pth` - saved model weights
- **Config**: `OUTPUT_DIR/config.yml` - used configuration

## Next Steps

1. **Verify smoke test passes**:
   ```bash
   python train.py --config_file configs/vessel/cnn_base.yml \
       SOLVER.MAX_EPOCHS 1
   ```

2. **Train for real**: Adjust hyperparameters in config or via command line

3. **Monitor training**: Check `output/transreid_LOG.txt` for progress
