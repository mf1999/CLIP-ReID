#!/bin/bash
# CLIP-ReID Training Commands for VesselReID

# ============================================================================
# SMOKE TEST - Verify setup works (1 epoch each)
# ============================================================================

# CNN Smoke Test
echo "Running CNN smoke test..."
python train.py --config_file configs/vessel/cnn_base.yml \
    SOLVER.MAX_EPOCHS 1 \
    OUTPUT_DIR ./output/smoke_test_cnn

# ViT Smoke Test
echo "Running ViT smoke test..."
python train.py --config_file configs/vessel/vit_base.yml \
    SOLVER.MAX_EPOCHS 1 \
    OUTPUT_DIR ./output/smoke_test_vit

# ============================================================================
# FULL TRAINING - CNN Model (ResNet50)
# ============================================================================

# Standard CNN training (120 epochs)
echo "Training CNN model..."
python train.py --config_file configs/vessel/cnn_base.yml

# CNN with larger batch size
python train.py --config_file configs/vessel/cnn_base.yml \
    SOLVER.IMS_PER_BATCH 64 \
    OUTPUT_DIR ./output/cnn_bs64

# CNN with custom learning rate
python train.py --config_file configs/vessel/cnn_base.yml \
    SOLVER.BASE_LR 0.0005 \
    OUTPUT_DIR ./output/cnn_lr0.0005

# CNN with more epochs
python train.py --config_file configs/vessel/cnn_base.yml \
    SOLVER.MAX_EPOCHS 200 \
    OUTPUT_DIR ./output/cnn_200ep

# ============================================================================
# FULL TRAINING - ViT Model (Vision Transformer B/16)
# ============================================================================

# Standard ViT training (120 epochs)
echo "Training ViT model..."
python train.py --config_file configs/vessel/vit_base.yml

# ViT with larger batch size (recommended for ViT)
python train.py --config_file configs/vessel/vit_base.yml \
    SOLVER.IMS_PER_BATCH 64 \
    OUTPUT_DIR ./output/vit_bs64

# ViT with custom learning rate
python train.py --config_file configs/vessel/vit_base.yml \
    SOLVER.BASE_LR 0.00001 \
    OUTPUT_DIR ./output/vit_lr1e5

# ViT with more epochs
python train.py --config_file configs/vessel/vit_base.yml \
    SOLVER.MAX_EPOCHS 200 \
    OUTPUT_DIR ./output/vit_200ep

# ============================================================================
# COMPARISON - Both models with consistent settings
# ============================================================================

# CNN with base settings
python train.py --config_file configs/vessel/cnn_base.yml \
    OUTPUT_DIR ./output/comparison_cnn

# ViT with base settings
python train.py --config_file configs/vessel/vit_base.yml \
    OUTPUT_DIR ./output/comparison_vit

# ============================================================================
# DISTRIBUTED TRAINING (Multi-GPU)
# ============================================================================

# CNN with 2 GPUs
# CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch \
#     --nproc_per_node=2 train.py \
#     --config_file configs/vessel/cnn_base.yml \
#     MODEL.DIST_TRAIN True

# ViT with 2 GPUs
# CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch \
#     --nproc_per_node=2 train.py \
#     --config_file configs/vessel/vit_base.yml \
#     MODEL.DIST_TRAIN True

# ============================================================================
# NOTES
# ============================================================================
#
# Dataset: VesselReID with full data (2,300 train, 378 query, 1,928 gallery)
#
# CNN Model (ResNet50):
#   - Default batch size: 32
#   - Default learning rate: 0.00035
#   - Default epochs: 120
#   - Good for quick training and baseline
#
# ViT Model (Vision Transformer B/16):
#   - Default batch size: 32
#   - Default learning rate: 0.000005 (lower for stability)
#   - Default epochs: 120
#   - Better for final performance but slower to train
#
# Output:
#   - Logs: output/{experiment}/transreid_LOG.txt
#   - Checkpoints: output/{experiment}/model_*.pth
#   - Config: output/{experiment}/config.yml
#
# Monitoring:
#   - Check logs in real-time: tail -f output/*/transreid_LOG.txt
#   - Track metrics across experiments
#
