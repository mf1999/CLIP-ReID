# CLIP-ReID VesselReID Setup Summary

## ✅ What Was Created

### 1. Folder Structure
```
CLIP-ReID/
├── data/VesselReID/
│   ├── normal_split/
│   │   ├── train/         (474 images - top 10 train vessels)
│   │   ├── query/         (20 images - top 10 query vessels)
│   │   └── gallery/       (484 images - top 10 gallery vessels)
│   └── extra_split/
│       ├── train/
│       ├── query_val/
│       ├── gallery_val/
│       ├── query_test/
│       └── gallery_test/
└── output/               (training outputs will go here)
```

All directories have `.gitkeep` files to maintain structure in git.

### 2. Dataset Handler
- **File**: `datasets/vesselreid.py`
- **Class**: `VesselReID`
- **Registered as**: `'vesselreid'` in dataloader factory
- **Handles**: 
  - Image naming convention: `{id}_c{cam}s{seq}_{frame}_{00}.jpg`
  - Automatic extraction of vessel IDs, cameras, and sequences
  - Train/query/gallery split management

### 3. Configuration Files

#### CNN-Based (ResNet50)
- **File**: `configs/vessel/cnn_base.yml`
- **Model**: ResNet50
- **Batch size**: 32
- **Learning rate**: 0.00035
- **Max epochs**: 120
- **Pixel normalization**: ImageNet standard

#### ViT-Based (Vision Transformer)
- **File**: `configs/vessel/vit_base.yml`
- **Model**: ViT-B-16
- **Batch size**: 32
- **Learning rate**: 0.000005 (lower for transformer)
- **Max epochs**: 120
- **Pixel normalization**: [0.5, 0.5, 0.5]

### 4. Documentation
- **File**: `TRAINING_SETUP.md` - Complete training guide
- **File**: `SETUP_SUMMARY.md` - This file

## 🚀 Quick Start

### Smoke Test (Quick Validation)

Run 1 epoch to verify everything works. Uses 978 minimal test images (10 vessels):

```bash
cd CLIP-ReID

# CNN smoke test (baseline, faster)
python train.py --config_file configs/vessel/cnn_base.yml \
    SOLVER.MAX_EPOCHS 1

# ViT smoke test (better accuracy, slower)
python train.py --config_file configs/vessel/vit_base.yml \
    SOLVER.MAX_EPOCHS 1
```

### Full Training

```bash
# Train CNN model
python train.py --config_file configs/vessel/cnn_base.yml

# Train ViT model
python train.py --config_file configs/vessel/vit_base.yml
```

### Training with Custom Parameters

```bash
# Larger batch size
python train.py --config_file configs/vessel/cnn_base.yml \
    SOLVER.IMS_PER_BATCH 64

# More epochs
python train.py --config_file configs/vessel/vit_base.yml \
    SOLVER.MAX_EPOCHS 200

# Custom output directory
python train.py --config_file configs/vessel/cnn_base.yml \
    OUTPUT_DIR ./results/experiment_001
```

## 📊 Expected Input Format

### Dataset Structure Requirements
```
{DATASETS.ROOT_DIR}/VesselReID/normal_split/
├── train/        - Training images (any number)
├── query/        - Query/probe images
└── gallery/      - Gallery/reference images
```

### Image Naming Format
`{vessel_id}_{camera}{sequence}_{frame}_{00}.jpg`

Examples:
- `0002_c1s1_000001_00.jpg`
- `0004_c2s1_000003_00.jpg`

The script automatically parses:
- Vessel ID (class label)
- Camera ID
- Sequence/view ID

## 🔍 Minimal 10-Vessel Smoke Test Dataset

The CLIP-ReID data folder contains a minimal subset for fast validation:

From `VesselReID_Dataset/normal_split/`:
- ✅ `train/` → 474 images (top 10 vessels)
- ✅ `query/` → 20 images (top 10 vessels)
- ✅ `gallery/` → 484 images (top 10 vessels)

**Total data**: 978 images (minimal but valid for smoke test)

**ReID Note**: Train/Query/Gallery have different vessel IDs (proper ReID split protocol)

**Scaling Up**: When ready for full training, replace data folder with all images from VesselReID_Dataset. The dataset class automatically detects all vessel IDs and images.

## 🛠️ Training Script Invocation

The training script `train.py` expects:

```bash
python train.py --config_file PATH_TO_CONFIG [OVERRIDES]
```

### Arguments
- `--config_file` - Required: path to YAML config file
- `opts` - Optional: command-line parameter overrides
- `--local_rank` - Optional: GPU rank (for distributed training)

### Config File Parameters
- `MODEL.*` - Architecture settings (backbone, losses)
- `INPUT.*` - Image preprocessing (size, normalization, augmentation)
- `DATALOADER.*` - Data loading (sampler, batch size, workers)
- `SOLVER.*` - Optimization (learning rate, epochs, schedule)
- `TEST.*` - Evaluation settings
- `DATASETS.*` - Dataset name and root path
- `OUTPUT_DIR` - Where to save logs and checkpoints

## ✨ Key Features

1. **Automatic dataset detection** - VesselReID loader automatically:
   - Counts unique vessel IDs
   - Detects cameras and sequences
   - Handles train/query/gallery splits

2. **Flexible training** - Can train both:
   - CNN-based models (ResNet50)
   - Transformer-based models (ViT)

3. **Minimal smoke test** - Just 10 vessels for fast validation:
   - 474 training images
   - 20 query images
   - 484 gallery images
   - 978 total images (fast to train!)

4. **Documented configs** - Two ready-to-use configs:
   - `cnn_base.yml` with CNN-specific settings
   - `vit_base.yml` with ViT-specific settings

## 📝 Next Steps

1. **Verify setup**:
   ```bash
   cd CLIP-ReID
   python train.py --config_file configs/vessel/cnn_base.yml \
       SOLVER.MAX_EPOCHS 1
   ```
   Check for successful epoch completion

2. **Run full training**:
   ```bash
   python train.py --config_file configs/vessel/cnn_base.yml
   ```
   or with ViT:
   ```bash
   python train.py --config_file configs/vessel/vit_base.yml
   ```

3. **Monitor results**:
   - Check `output/*/transreid_LOG.txt` for training progress
   - Model checkpoints saved to `output/*/`

## 🐛 Troubleshooting

**"VesselReID is not available"**
→ Verify `DATASETS.ROOT_DIR: './data'` is correct, images exist in `CLIP-ReID/data/VesselReID/normal_split/`

**Out of memory error**
→ Reduce `SOLVER.IMS_PER_BATCH` (try 16 or 8)

**Image parsing fails**
→ Ensure filenames match pattern: `{id}_c{cam}s{seq}_{frame}_{00}.jpg`

## 📚 For More Details

See `TRAINING_SETUP.md` for comprehensive documentation on:
- Full file structure
- Detailed config explanations
- Training command examples
- Output file descriptions
