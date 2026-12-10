"""F2 of the v4.10 run: counterfactual distillation with masked context (MODEL.CF_DISTILL.*).

Port of Xiao, Tang, Wei, Liu, Lin, CVPR 2023, "Masked Images Are Counterfactual Samples for Robust
Fine-tuning" (arXiv 2303.03052). Source: github.com/Coxy7/robust-finetuning, commit fa8702ff
(clone in SibenikReID/cache/ext/robust-finetuning). Objective (Eq. 2):

    L = L_task(x) + beta * MSE(f_teacher(x_cf), f_student(x_cf))

x_cf is the image x with its CONTEXT patches (outside the vessel) replaced by the pixels of one
other image (single-fill). The teacher is the frozen image encoder with the published CLIP
weights. The task losses (ID, triplet, i2t) stay on x. The feature is the image embedding
ln_post(CLS) @ proj (512-d, not normalized): img_feature_proj of make_model_clipreid.py.

Differences from the repo, each one on purpose:
* The mask is the SAM 2 vessel mask of the crop (datasets/cf_data.py), not the CAM of the student.
  The patch score is the vessel share of the patch (0..1), so the repo's division by the CAM
  maximum is not needed. The context rule is the repo's rule for ctx_mask=True: score <= threshold.
* The partner of a crop is a crop of ANOTHER identity and ANOTHER clip (partner_idx). The repo's
  torch.randperm can pick the crop itself.
* Refill 'plate': the pixels come from a donor plate (datasets/cf_data.py) instead of a batch crop.
* The teacher is built like our student (positional embedding resized to the 12 x 24 grid).
* AMP: the teacher runs in fp16, the MSE in fp32.

Every function that comes from the repo names its file and lines in a comment.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


# ── ported from robust-finetuning ────────────────────────────────────────────────────────────
def ctx_pixel_mask(score, size, threshold):
    """(N, 1, H, W) bool mask of the CONTEXT pixels from a patch score (N, h, w).

    Port of CAMMaskSingleFill.forward with ctx_mask=True: robust-finetuning fa8702ff,
    utils/masking.py lines 164-166 (`mask = (cam > threshold).unsqueeze(1)`, then `mask = ~mask`),
    with the NEAREST upsample of the patch score that get_MMCAM / RandMaskSingleFill use
    (utils/masking.py line 133, `TF.resize(p, (H, W), InterpolationMode.NEAREST)`).
    """
    cam = TF.resize(score, list(size), InterpolationMode.NEAREST)   # (N, H, W)
    mask = (cam > threshold).unsqueeze(1)
    return ~mask


def single_fill(images, mask, idx, plates=None, use_plate=None):
    """Single-fill: the masked pixels take the pixels of ONE other image at the same positions.

    Port of CAMMaskSingleFill.forward: robust-finetuning fa8702ff, utils/masking.py line 170,
    `images * (~mask) + images[idx] * (mask)`. With `plates` the sample n takes plates[n] instead
    of images[idx[n]] where use_plate[n] is True (refill 'plate'). Without plates the line is the repo's.
    """
    fill = images[idx]
    if plates is not None:
        fill = torch.where(use_plate.view(-1, 1, 1, 1), plates, fill)
    return images * (~mask) + fill * (mask)


def distill_loss(student, teacher):
    """MSE between the feature of the student and of the teacher, both on x_cf.

    Port of robust-finetuning fa8702ff: main_distill.py line 160 (`nn.MSELoss()`, mean over the
    batch and the feature dimensions) and trainers/distill_trainer.py line 84
    (`criterion_fd(features_masked, features_teacher_masked)`). The features are fp32.
    """
    return nn.MSELoss()(student.float(), teacher.float())


def image_feature(encoder_out):
    """The distilled feature of our image encoder output (x11, x12, xproj): ln_post(CLS) @ proj.

    robust-finetuning fa8702ff, models/clip/model.py lines 263-266 (`x = self.ln_post(x[:, 0, :])`,
    `x = x @ self.proj`) is the CLS row of xproj in model/clip/model.py (ln_post and proj act on
    every token there, so the CLS row is the same value).
    """
    return encoder_out[2][:, 0]


# ── ours ─────────────────────────────────────────────────────────────────────────────────────
def partner_idx(pids, clips, rng):
    """(idx, has_partner): for each sample one other sample of the batch with another identity and
    another clip, drawn with rng.choice (python `random` module or an object with choice).
    Without a candidate idx[n] = n and has_partner[n] = False (that sample gets no distillation term)."""
    n = len(pids)
    p, c = pids.tolist(), clips.tolist()
    idx, ok = [], []
    for i in range(n):
        cand = [j for j in range(n) if p[j] != p[i] and c[j] != c[i]]
        idx.append(rng.choice(cand) if cand else i)
        ok.append(bool(cand))
    return torch.tensor(idx, dtype=torch.long), torch.tensor(ok, dtype=torch.bool)


def build_teacher(cfg):
    """The frozen image encoder with the published CLIP weights, on the 12 x 24 grid of the student,
    in fp16 on the GPU, eval mode, no gradient (the weights that stage 2 starts from)."""
    from model.make_model_clipreid import load_clip_to_cpu
    h = int((cfg.INPUT.SIZE_TRAIN[0] - 16) // cfg.MODEL.STRIDE_SIZE[0] + 1)
    w = int((cfg.INPUT.SIZE_TRAIN[1] - 16) // cfg.MODEL.STRIDE_SIZE[1] + 1)
    visual = load_clip_to_cpu(cfg.MODEL.NAME, h, w, cfg.MODEL.STRIDE_SIZE[0]).visual
    return visual.half().cuda().eval().requires_grad_(False)


class CFDistill:
    """Stage-2 helper: the teacher and the distillation loss of one batch."""

    def __init__(self, cfg):
        c = cfg.MODEL.CF_DISTILL
        assert cfg.MODEL.NAME == 'ViT-B-16', 'F2 distills the ViT-B-16 embedding'
        assert not cfg.MODEL.SIE_CAMERA and not cfg.MODEL.SIE_VIEW and not cfg.MODEL.DIST_TRAIN
        self.weight, self.two_pass = float(c.WEIGHT), bool(c.TWO_PASS)
        self.teacher = build_teacher(cfg)

    def loss(self, model, cf, device='cuda'):
        """(mse, n_valid) for the batch, or (None, 0) without a valid sample. mse has a graph through
        the student only; the teacher runs without gradient. Call inside amp.autocast."""
        valid = cf['valid'].to(device)
        n = int(valid.sum())
        if n == 0:
            return None, 0
        xcf = cf['xcf'].to(device)[valid]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            f_teacher = image_feature(self.teacher(xcf))
        bare = model.module if hasattr(model, 'module') else model
        f_student = image_feature(bare.image_encoder(xcf))
        return distill_loss(f_student, f_teacher), n
