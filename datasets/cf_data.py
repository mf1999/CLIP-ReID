"""Data side of F2 (counterfactual distillation, MODEL.CF_DISTILL.*, default off).

For every train crop the dataset makes, with the SAME geometric augmentation as the image, the
vessel mask and (for the refill 'plate') the donor plate at the box of the crop:

    x    the training image, as in the old loader (Resize, flip, Pad, RandomCrop, Normalize, RandomErasing)
    xg   the same image before RandomErasing (the source of the counterfactual image)
    frac the vessel share of each 16 x 16 patch of the 12 x 24 grid (avg_pool2d of the mask)

How the alignment holds. The old loader draws two random numbers for the geometry: the flip
(torch.rand) and the crop offset (torch.randint in RandomCrop.get_params). This file draws them
once, in the same order, and applies the resulting flip and crop to the image, the mask and the
plate with torchvision.transforms.functional. The image x is therefore the same tensor as the
old loader gives for the same seed (checked in fix410_f2_check.py). The mask follows F1's flip
of the vessel (BgSwap.last_flip), because F1 flips the vessel inside the crop.

The collate function (CFCollate) then builds the counterfactual image x_cf of each batch with
the ported functions of loss/cf_distill.py: the context patches take the pixels of the plate
(mode 1) or of another crop of the batch (mode 2). A crop without a valid mask, and a crop
without a partner, gets mode 0 and no distillation term.

The mask files, the crop table and the donor plates are those of F1 (datasets/bg_swap.py,
INPUT.BG_SWAP.CROP_META / MASKS_DIR / MASK_GATE / PLATES_NPY_DIR); the donor rule is its rule
(session first, then clip, only TRAIN clips, at most MAX_UNSEEN never-seen plate pixels).
With MODEL.CF_DISTILL.WEIGHT 0 make_dataloader does not import this file.
"""
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from timm.data.random_erasing import RandomErasing

from .bases import ImageDataset, read_image
from .bg_swap import BgSwap
from loss import cf_distill

PATCH = 16


class CFData:
    """Geometry, mask and plate of one crop. Built in make_dataloader, used by CFImageDataset."""

    def __init__(self, cfg):
        c = cfg.MODEL.CF_DISTILL
        assert c.REFILL in ('batch', 'plate', 'mix'), c.REFILL
        self.refill, self.mix_p = c.REFILL, float(c.MIX_PLATE_PROB)
        # F1's loader code with PROB forced on: it reads the crop table, the mask gate and the donors.
        bc = cfg.clone()
        bc.defrost()
        bc.INPUT.BG_SWAP.PROB = 1.0
        for k in ('CROP_META', 'MASKS_DIR', 'PLATES_NPY_DIR'):
            assert bc.INPUT.BG_SWAP[k], 'F2 needs INPUT.BG_SWAP.' + k
        self.bs = BgSwap(bc, stats=False)
        self.clip_id = {cl: i for i, cl in enumerate(sorted({m[0] for m in self.bs.meta.values()}))}
        self.size = tuple(cfg.INPUT.SIZE_TRAIN)
        assert self.size[0] % PATCH == 0 and self.size[1] % PATCH == 0
        self.flip_p = cfg.INPUT.PROB
        self.resize_img = T.Resize(self.size, interpolation=3)    # = the old loader (3 = bicubic)
        self.resize_mask = T.Resize(self.size, interpolation=2)   # bilinear: soft edge, share per patch
        self.pad = T.Pad(cfg.INPUT.PADDING)
        self.norm = T.Compose([T.ToTensor(), T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)])
        self.erase = RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu')
        self._pid = None

    def _rng(self):
        """Own numpy Generator per process. Not the Generator of F1's BgSwap: that one has the same
        seed in the same worker and would make the swap and the refill choices equal."""
        if self._pid != os.getpid():
            self._pid = os.getpid()
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self.rng = np.random.default_rng([int(torch.initial_seed()) % (2 ** 63), wid, 2])
        return self.rng

    # ── the pure part: one geometry for the image, the mask and the plate ────────────────────
    def augment(self, img, mask=None, plate=None):
        """(x, xg, frac, xplate). img, plate: PIL RGB. mask: PIL 'L' (0/255) or None.

        Random calls, in the order of the old loader: torch.rand (flip), torch.randint x2 (crop),
        then the python `random` of RandomErasing. frac is None without a mask, xplate without a plate.
        """
        img = self.resize_img(img)
        if mask is not None:
            mask = self.resize_mask(mask)
        if plate is not None:
            plate = self.resize_img(plate)
        if torch.rand(1) < self.flip_p:
            img, mask, plate = (None if t is None else TF.hflip(t) for t in (img, mask, plate))
        img, mask, plate = (None if t is None else self.pad(t) for t in (img, mask, plate))
        i, j, h, w = T.RandomCrop.get_params(img, self.size)
        img, mask, plate = (None if t is None else TF.crop(t, i, j, h, w) for t in (img, mask, plate))
        xg = self.norm(img)
        x = self.erase(xg.clone())
        frac = None if mask is None else Fn.avg_pool2d(TF.to_tensor(mask), PATCH)[0]   # (12, 24)
        return x, xg, frac, (None if plate is None else self.norm(plate))

    # ── one sample ───────────────────────────────────────────────────────────────────────────
    def sample(self, img, img_path, fg_flip=False):
        """(x, item). item: xg, frac (all ones without a valid mask), plate (or None), mode, clip, pid.
        mode: 0 no distillation term (no valid mask), 1 refill from a plate, 2 refill from the batch."""
        bs = self.bs
        bs._ensure_proc()
        key = Path(img_path).stem
        clip, _, pid, x1, y1, x2, y2, cw, ch = bs.meta[key]
        mask = bs.read_mask(key, (cw, ch)) if img.size == (cw, ch) else None
        plate, mode = None, 0
        if mask is not None:
            if fg_flip:
                mask = np.ascontiguousarray(mask[:, ::-1])
            mode = 2
            rng = self._rng()
            if self.refill == 'plate' or (self.refill == 'mix' and rng.random() < self.mix_p):
                donor = bs.pick_donor(rng, clip, (x1, y1, x2, y2))
                if donor is not None:   # no donor: this crop takes the batch refill
                    reg = bs._region(donor, 'plate', (x1, y1, x2, y2))
                    if reg.shape[:2] == (ch, cw):
                        plate, mode = Image.fromarray(np.ascontiguousarray(reg[..., ::-1])), 1
        x, xg, frac, xp = self.augment(img, None if mask is None else Image.fromarray(mask), plate)
        if frac is None:
            frac = torch.ones(self.size[0] // PATCH, self.size[1] // PATCH)   # all vessel: no context patch
        return x, {'xg': xg, 'frac': frac, 'plate': xp, 'mode': mode, 'clip': self.clip_id[clip], 'pid': pid}


class CFImageDataset(ImageDataset):
    """ImageDataset that also returns the counterfactual data. The 5th field (the file name in the
    old dataset) holds the item dict; CFCollate reads it. F1's pre_transform runs first."""

    def __init__(self, dataset, transform, cf):
        super().__init__(dataset, transform)
        self.cf = cf
        self.cf.bs.check_coverage([p for p, _, _, _ in dataset])

    def __getitem__(self, index):
        img_path, pid, camid, trackid = self.dataset[index]
        img = read_image(img_path)
        fg_flip = False
        if self.pre_transform is not None:
            img = self.pre_transform(img, img_path)
            fg_flip = bool(getattr(self.pre_transform, 'last_flip', False))
        x, item = self.cf.sample(img, img_path, fg_flip)
        return x, pid, camid, trackid, item


class CFCollate:
    """Collate of the train batch: (imgs, pids, camids, viewids, cf). cf: xcf (N, 3, H, W) fp16,
    valid (N,) bool, ctx (N,) share of context patches, mode (N,) 0/1/2."""

    def __init__(self, cfg):
        self.thr = float(cfg.MODEL.CF_DISTILL.CTX_MAX_FG)
        self.size = tuple(cfg.INPUT.SIZE_TRAIN)

    def __call__(self, batch):
        imgs, pids, camids, viewids, items = zip(*batch)
        pids = torch.tensor(pids, dtype=torch.int64)
        xg = torch.stack([it['xg'] for it in items])
        frac = torch.stack([it['frac'] for it in items])
        mode = torch.tensor([it['mode'] for it in items])
        clips = torch.tensor([it['clip'] for it in items])
        plates = torch.zeros_like(xg)
        for n, it in enumerate(items):
            if it['mode'] == 1:
                plates[n] = it['plate']
        mask = cf_distill.ctx_pixel_mask(frac, self.size, self.thr)           # (N, 1, H, W) bool
        idx, has_partner = cf_distill.partner_idx(pids, clips, random)
        mode = torch.where((mode == 2) & ~has_partner, torch.zeros_like(mode), mode)
        xcf = cf_distill.single_fill(xg, mask, idx, plates, mode == 1)
        ctx = (frac <= self.thr).float().mean((1, 2))                          # share of context patches
        cf = {'xcf': xcf.half(), 'valid': mode > 0, 'ctx': ctx, 'mode': mode}
        return (torch.stack(imgs, dim=0), pids, torch.tensor(camids, dtype=torch.int64),
                torch.tensor(viewids, dtype=torch.int64), cf)
