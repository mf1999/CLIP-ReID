from yacs.config import CfgNode as CN

# -----------------------------------------------------------------------------
# Convention about Training / Test specific parameters
# -----------------------------------------------------------------------------
# Whenever an argument can be either used for training or for testing, the
# corresponding name will be post-fixed by a _TRAIN for a training parameter,

# -----------------------------------------------------------------------------
# Config definition
# -----------------------------------------------------------------------------

_C = CN()
# -----------------------------------------------------------------------------
# MODEL
# -----------------------------------------------------------------------------
_C.MODEL = CN()
# Using cuda or cpu for training
_C.MODEL.DEVICE = "cuda"
# ID number of GPU
_C.MODEL.DEVICE_ID = '0'
# Name of backbone
_C.MODEL.NAME = 'resnet50'
# Last stride of backbone
_C.MODEL.LAST_STRIDE = 1
# Path to pretrained model of backbone
_C.MODEL.PRETRAIN_PATH = ''

# Use ImageNet pretrained model to initialize backbone or use self trained model to initialize the whole model
# Options: 'imagenet' , 'self' , 'finetune'
_C.MODEL.PRETRAIN_CHOICE = 'imagenet'

# If train with BNNeck, options: 'bnneck' or 'no'
_C.MODEL.NECK = 'bnneck'
# If train loss include center loss, options: 'yes' or 'no'. Loss with center loss has different optimizer configuration
_C.MODEL.IF_WITH_CENTER = 'no'

_C.MODEL.ID_LOSS_TYPE = 'softmax'
_C.MODEL.ID_LOSS_WEIGHT = 1.0
_C.MODEL.TRIPLET_LOSS_WEIGHT = 1.0
_C.MODEL.I2T_LOSS_WEIGHT = 1.0

_C.MODEL.METRIC_LOSS_TYPE = 'triplet'
# If train with multi-gpu ddp mode, options: 'True', 'False'
_C.MODEL.DIST_TRAIN = False
# If train with soft triplet loss, options: 'True', 'False'
_C.MODEL.NO_MARGIN = False
# If train with label smooth, options: 'on', 'off'
_C.MODEL.IF_LABELSMOOTH = 'on'
# If train with arcface loss, options: 'True', 'False'
_C.MODEL.COS_LAYER = False

# Transformer setting
_C.MODEL.DROP_PATH = 0.1
_C.MODEL.DROP_OUT = 0.0
_C.MODEL.ATT_DROP_RATE = 0.0
_C.MODEL.TRANSFORMER_TYPE = 'None'
_C.MODEL.STRIDE_SIZE = [16, 16]

# SIE Parameter
_C.MODEL.SIE_COE = 3.0
_C.MODEL.SIE_CAMERA = False
_C.MODEL.SIE_VIEW = False

# Vessel-class supervision (train_clipreid.py only). Every part is off by default,
# and with LABELS '' the model, the sampler and the losses are the upstream ones.
_C.MODEL.CLASS_AUX = CN()
# CSV with the columns pid,split,cls. Training reads only the rows with split 'train'.
# 'bad unit' gives class index -1: no class loss for that identity.
_C.MODEL.CLASS_AUX.LABELS = ''
# Class names in index order
_C.MODEL.CLASS_AUX.NAMES = []
# 1-based ViT block. The CLS token of its output feeds the hidden class head.
_C.MODEL.CLASS_AUX.MID_BLOCK = 9
# Loss weight of the hidden class head (0 = no hidden head)
_C.MODEL.CLASS_AUX.MID_WEIGHT = 0.0
# Loss weight of the final class head on the pre-BN CLS feature (0 = no final head)
_C.MODEL.CLASS_AUX.FINAL_WEIGHT = 0.0
# Stage-2 LR of the class heads = the LR of their parameter group x LR_FACTOR
_C.MODEL.CLASS_AUX.LR_FACTOR = 1.0
# Put the class words of each identity in its text prompt
_C.MODEL.CLASS_AUX.PROMPT = False
# Prompt words of each class, in the order of NAMES
_C.MODEL.CLASS_AUX.PROMPT_WORDS = []

# Clip-aware proxies (F3 of the v4.10 run; train_clipreid.py only). Port of CAP, Wang et al.,
# AAAI 2021 (loss/clip_proxy.py). The clip is the camera, the train identity is the cluster,
# a proxy is one (identity, clip) pair. Off by default: WEIGHT 0 builds no memory and makes no
# extra pass. The clip table is also needed by DATALOADER.SAME_CLIP_NEG.
_C.MODEL.CLIP_PROXY = CN()
# Weight of (intra loss + INTER_WEIGHT * inter loss) in the stage-2 loss (0 = off)
_C.MODEL.CLIP_PROXY.WEIGHT = 0.0
# CSV with the columns key (file name stem), session, clip (SibenikReID/cache/shortcut_train/crop_meta.csv)
_C.MODEL.CLIP_PROXY.CLIP_TABLE = ''
# Temperature (CAP inv_beta, train_cap.py line 317)
_C.MODEL.CLIP_PROXY.TEMP = 0.07
# Weight of the old memory entry in the momentum update (CAP inv_alpha, train_cap.py line 318)
_C.MODEL.CLIP_PROXY.MOMENTUM = 0.2
# Weight of the inter-clip loss (CAP lambda, CamAwareMemory.py line 113)
_C.MODEL.CLIP_PROXY.INTER_WEIGHT = 0.5
# Hard negative proxies of the inter-clip loss (CAP bg_knn)
_C.MODEL.CLIP_PROXY.HARD_NEG = 50
# First stage-2 epoch (1-based) with the inter-clip loss (CAP crosscam_epoch 5, 0-based)
_C.MODEL.CLIP_PROXY.INTER_START_EPOCH = 6
# The memory is rebuilt from the model at the start of stage 2 and then every REINIT_PERIOD epochs
_C.MODEL.CLIP_PROXY.REINIT_PERIOD = 10
# Memory feature: 'test' = normalized cat(pre-BN 768, projected 512), the retrieval feature | 'proj' = the 512-d part
_C.MODEL.CLIP_PROXY.FEATURE = 'test'

# Counterfactual distillation with masked context (F2 of the v4.10 run; train_clipreid.py only).
# Port of Xiao et al., CVPR 2023 (loss/cf_distill.py, datasets/cf_data.py). Off by default:
# WEIGHT 0 builds no teacher, makes no second forward pass, and the loader returns the old tuple.
# The vessel masks and the donor plates come from the paths of INPUT.BG_SWAP (CROP_META,
# MASKS_DIR, MASK_GATE, PLATES_NPY_DIR). INPUT.BG_SWAP.PROB can stay 0.
_C.MODEL.CF_DISTILL = CN()
# Weight beta of the distillation loss (paper: 30; 0 = off)
_C.MODEL.CF_DISTILL.WEIGHT = 0.0
# Source of the pixels that replace the context patches: 'batch' (a crop of another identity and
# another clip in the batch, the single-fill of the repo) | 'plate' (the plate of another TRAIN
# clip at the box of the crop) | 'mix' (a sample takes 'plate' with probability MIX_PLATE_PROB)
_C.MODEL.CF_DISTILL.REFILL = 'batch'
_C.MODEL.CF_DISTILL.MIX_PLATE_PROB = 0.5
# A 16 x 16 patch is context when the vessel covers at most this share of it. The repo masks the
# patches with a CAM score <= threshold (CtxMaskSingleFill(0.5) in example.sh). That threshold is on a
# CAM score normalized by its maximum, not on a pixel share, so the two values are not the same rule.
_C.MODEL.CF_DISTILL.CTX_MAX_FG = 0.5
# True = two backward passes and one optimizer step (the stage-2 loss at the full batch, then
# the distillation loss), which keeps the batch small in memory. False = one graph.
_C.MODEL.CF_DISTILL.TWO_PASS = True

# Consistency loss between a clean view and a background-swapped view (v4.11 run; train_clipreid.py
# only; port of the Jensen-Shannon loss of AugMix, loss/bg_consist.py). Off by default: WEIGHT 0
# makes no second view, no extra forward pass, and the loader returns the old tuple.
# With WEIGHT > 0 the swap runs in view 2 only (probability 1, the kinds of INPUT.BG_SWAP).
# Set INPUT.BG_SWAP.PROB 0, so that view 1 stays clean. The task losses use view 1 only.
_C.MODEL.BG_CONSIST = CN()
_C.MODEL.BG_CONSIST.WEIGHT = 0.0   # AugMix: 12

# -----------------------------------------------------------------------------
# INPUT
# -----------------------------------------------------------------------------
_C.INPUT = CN()
# Size of the image during training
_C.INPUT.SIZE_TRAIN = [384, 128]
# Size of the image during test
_C.INPUT.SIZE_TEST = [384, 128]
# Random probability for image horizontal flip
_C.INPUT.PROB = 0.5
# Random probability for random erasing
_C.INPUT.RE_PROB = 0.5
# Values to be used for image normalization
_C.INPUT.PIXEL_MEAN = [0.485, 0.456, 0.406]
# Values to be used for image normalization
_C.INPUT.PIXEL_STD = [0.229, 0.224, 0.225]
# Value of padding size
_C.INPUT.PADDING = 10

# F1 background swap (v4.10, train_clipreid.py stage 2 only; datasets/bg_swap.py). PROB 0 = off:
# no object is created and no random number is drawn.
_C.INPUT.BG_SWAP = CN()
_C.INPUT.BG_SWAP.PROB = 0.0                 # Tian et al. 2018 p; 0.5 in the F1 arm
_C.INPUT.BG_SWAP.KINDS = ['plate', 'plate_photo', 'gauss', 'tile', 'hist', 'adv']
_C.INPUT.BG_SWAP.KIND_WEIGHTS = [0.25, 0.35, 0.10, 0.10, 0.05, 0.15]
_C.INPUT.BG_SWAP.MAX_EXACT_SHARE = 0.333    # circularity guard: weight of kind plate, and measured share
_C.INPUT.BG_SWAP.FEATHER_SIGMA = 1.0
_C.INPUT.BG_SWAP.MAX_UNSEEN = 0.10          # donor rule: never-seen plate share at the box
_C.INPUT.BG_SWAP.PHOTO_PROB = 0.5           # for each photometric change, kind plate_photo
_C.INPUT.BG_SWAP.GAMMA = [0.70, 1.30]
_C.INPUT.BG_SWAP.WB_R = [0.85, 1.15]
_C.INPUT.BG_SWAP.WB_G = [0.92, 1.08]
_C.INPUT.BG_SWAP.HAZE_ALPHA = [0.0, 0.30]
_C.INPUT.BG_SWAP.HAZE_GRAY = [200, 230]
_C.INPUT.BG_SWAP.HUE_DEG = 15.0
_C.INPUT.BG_SWAP.SAT = [0.6, 1.6]
_C.INPUT.BG_SWAP.CONTRAST = [0.6, 1.4]
_C.INPUT.BG_SWAP.FG_FLIP_PROB = 0.5         # flip of the vessel and its mask, independent of the background
_C.INPUT.BG_SWAP.FG_LIGHT_PROB = 0.5
_C.INPUT.BG_SWAP.FG_GAIN = [0.80, 1.25]
_C.INPUT.BG_SWAP.FG_TEMP = [0.90, 1.10]
_C.INPUT.BG_SWAP.ADV_CANDIDATES = 32        # read by SibenikReID/scripts/fix410_f1hook.py
_C.INPUT.BG_SWAP.ADV_KEEP = 4
_C.INPUT.BG_SWAP.ADV_SCORE = 'own'          # 'own' (lowest cosine to own centroid) | 'other' (highest to another)
_C.INPUT.BG_SWAP.ADV_CLEAN = 4              # clean crops of each identity for its centroid
_C.INPUT.BG_SWAP.CROP_META = ''             # SibenikReID/cache/shortcut_train/crop_meta.csv
_C.INPUT.BG_SWAP.PLATES_NPY_DIR = ''        # SibenikReID/cache/shortcut_train/plates_npy (+ donors.json)
_C.INPUT.BG_SWAP.MASKS_DIR = ''             # SibenikReID/cache/shortcut_train/masks
_C.INPUT.BG_SWAP.MASK_GATE = ''             # mask_gate_train.csv (columns key, mask_ok); '' = every mask file is valid
_C.INPUT.BG_SWAP.ADV_DIR = ''               # '' = <OUTPUT_DIR>/bg_adv
_C.INPUT.BG_SWAP.STATS_DIR = ''             # '' = <OUTPUT_DIR>/bg_swap_stats
_C.INPUT.BG_SWAP.CLASSES = ''               # classes_v4_8.csv, for the swap rate by vessel type
_C.INPUT.BG_SWAP.ALLOW_PARTIAL = False      # True = donors.json may be incomplete (tests only)
# v4.11 run: swap-probability curriculum. '' = off, the constant PROB for every epoch.
# 'linear' = PROB up to epoch PROB_EPOCHS[0], then a linear fall to PROB_END at epoch PROB_EPOCHS[1]
# (1-based), then PROB_END. The processor sets the probability on the dataset object in the main
# process before each epoch. The loader has no persistent workers, so each epoch forks new workers.
_C.INPUT.BG_SWAP.PROB_SCHEDULE = ''
_C.INPUT.BG_SWAP.PROB_END = 0.0
_C.INPUT.BG_SWAP.PROB_EPOCHS = [10, 50]

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
_C.DATASETS = CN()
# List of the dataset names for training, as present in paths_catalog.py
_C.DATASETS.NAMES = ('market1501')
# Root directory where datasets should be used (and downloaded if not found)
_C.DATASETS.ROOT_DIR = ('../data')


# -----------------------------------------------------------------------------
# DataLoader
# -----------------------------------------------------------------------------
_C.DATALOADER = CN()
# Number of data loading threads
_C.DATALOADER.NUM_WORKERS = 8
# Sampler for data loading
_C.DATALOADER.SAMPLER = 'softmax'
# Number of instance for one batch
_C.DATALOADER.NUM_INSTANCE = 16
# Stage 2: class-aware P x K sampler (needs MODEL.CLASS_AUX.LABELS)
_C.DATALOADER.CLASS_AWARE = False
# Stage 2: P x K sampler with same-clip identity pairs in each batch (needs MODEL.CLIP_PROXY.CLIP_TABLE)
_C.DATALOADER.SAME_CLIP_NEG = False
# Clips with two identities each in a batch (the other identities are random)
_C.DATALOADER.SAME_CLIP_PAIRS = 2

# ---------------------------------------------------------------------------- #
# Solver
_C.SOLVER = CN()
_C.SOLVER.SEED = 1234
_C.SOLVER.MARGIN = 0.3

# stage1
# ---------------------------------------------------------------------------- #
# Name of optimizer
_C.SOLVER.STAGE1 = CN()

_C.SOLVER.STAGE1.IMS_PER_BATCH = 64

_C.SOLVER.STAGE1.OPTIMIZER_NAME = "Adam"
# Number of max epoches
_C.SOLVER.STAGE1.MAX_EPOCHS = 100
# Base learning rate
_C.SOLVER.STAGE1.BASE_LR = 3e-4
# Momentum
_C.SOLVER.STAGE1.MOMENTUM = 0.9

# Settings of weight decay
_C.SOLVER.STAGE1.WEIGHT_DECAY = 0.0005
_C.SOLVER.STAGE1.WEIGHT_DECAY_BIAS = 0.0005

# warm up factor
_C.SOLVER.STAGE1.WARMUP_FACTOR = 0.01
#  warm up epochs
_C.SOLVER.STAGE1.WARMUP_EPOCHS = 5
_C.SOLVER.STAGE1.WARMUP_LR_INIT = 0.01
_C.SOLVER.STAGE1.LR_MIN = 0.000016

_C.SOLVER.STAGE1.WARMUP_ITERS = 500
# method of warm up, option: 'constant','linear'
_C.SOLVER.STAGE1.WARMUP_METHOD = "linear"

_C.SOLVER.STAGE1.COSINE_MARGIN = 0.5
_C.SOLVER.STAGE1.COSINE_SCALE = 30

# epoch number of saving checkpoints
_C.SOLVER.STAGE1.CHECKPOINT_PERIOD = 10
# iteration of display training log
_C.SOLVER.STAGE1.LOG_PERIOD = 100
# epoch number of validation
# Number of images per batch
# This is global, so if we have 8 GPUs and IMS_PER_BATCH = 128, each GPU will
# contain 16 images per batch
# _C.SOLVER.STAGE1.IMS_PER_BATCH = 64
_C.SOLVER.STAGE1.EVAL_PERIOD = 10

# ---------------------------------------------------------------------------- #
# Solver
# stage1
# ---------------------------------------------------------------------------- #
_C.SOLVER.STAGE2 = CN()

_C.SOLVER.STAGE2.IMS_PER_BATCH = 64
# Name of optimizer
_C.SOLVER.STAGE2.OPTIMIZER_NAME = "Adam"
# Number of max epoches
_C.SOLVER.STAGE2.MAX_EPOCHS = 100
# Base learning rate
_C.SOLVER.STAGE2.BASE_LR = 3e-4
# Whether using larger learning rate for fc layer
_C.SOLVER.STAGE2.LARGE_FC_LR = False
# Factor of learning bias
_C.SOLVER.STAGE2.BIAS_LR_FACTOR = 1
# Momentum
_C.SOLVER.STAGE2.MOMENTUM = 0.9
# Margin of triplet loss
# Learning rate of SGD to learn the centers of center loss
_C.SOLVER.STAGE2.CENTER_LR = 0.5
# Balanced weight of center loss
_C.SOLVER.STAGE2.CENTER_LOSS_WEIGHT = 0.0005

# Settings of weight decay
_C.SOLVER.STAGE2.WEIGHT_DECAY = 0.0005
_C.SOLVER.STAGE2.WEIGHT_DECAY_BIAS = 0.0005

# decay rate of learning rate
_C.SOLVER.STAGE2.GAMMA = 0.1
# decay step of learning rate
_C.SOLVER.STAGE2.STEPS = (40, 70)
# warm up factor
_C.SOLVER.STAGE2.WARMUP_FACTOR = 0.01
#  warm up epochs
_C.SOLVER.STAGE2.WARMUP_EPOCHS = 5
_C.SOLVER.STAGE2.WARMUP_LR_INIT = 0.01
_C.SOLVER.STAGE2.LR_MIN = 0.000016


_C.SOLVER.STAGE2.WARMUP_ITERS = 500
# method of warm up, option: 'constant','linear'
_C.SOLVER.STAGE2.WARMUP_METHOD = "linear"

_C.SOLVER.STAGE2.COSINE_MARGIN = 0.5
_C.SOLVER.STAGE2.COSINE_SCALE = 30

# epoch number of saving checkpoints
_C.SOLVER.STAGE2.CHECKPOINT_PERIOD = 10
# iteration of display training log
_C.SOLVER.STAGE2.LOG_PERIOD = 100
# epoch number of validation
_C.SOLVER.STAGE2.EVAL_PERIOD = 10
# Eval hook (train_clipreid.py only): '<abs path to .py>:<function>'. After each saved
# checkpoint, processor_clipreid_stage2 calls function(model, cfg, epoch, logger) with the RNG
# states restored afterwards. '' (default) = off.
_C.SOLVER.STAGE2.EVAL_HOOK = ''
# Number of images per batch
# This is global, so if we have 8 GPUs and IMS_PER_BATCH = 128, each GPU will
# contain 16 images per batch

# ---------------------------------------------------------------------------- #
# TEST
# ---------------------------------------------------------------------------- #

_C.TEST = CN()
# Number of images per batch during test
_C.TEST.IMS_PER_BATCH = 128
# If test with re-ranking, options: 'True','False'
_C.TEST.RE_RANKING = False
# Path to trained model
_C.TEST.WEIGHT = ""
# Which feature of BNNeck to be used for test, before or after BNNneck, options: 'before' or 'after'
_C.TEST.NECK_FEAT = 'after'
# Whether feature is nomalized before test, if yes, it is equivalent to cosine distance
_C.TEST.FEAT_NORM = 'yes'

# Name for saving the distmat after testing.
_C.TEST.DIST_MAT = "dist_mat.npy"
# Whether calculate the eval score option: 'True', 'False'
_C.TEST.EVAL = False
# ---------------------------------------------------------------------------- #
# Misc options
# ---------------------------------------------------------------------------- #
# Path to checkpoint and saved log of trained model
_C.OUTPUT_DIR = ""
