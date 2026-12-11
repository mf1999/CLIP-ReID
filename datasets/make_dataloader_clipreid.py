import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .bases import ImageDataset
from timm.data.random_erasing import RandomErasing
from .sampler import RandomIdentitySampler, ClassAwareIdentitySampler, SameClipIdentitySampler
import csv
from .dukemtmcreid import DukeMTMCreID
from .market1501 import Market1501
from .msmt17 import MSMT17
from .sampler_ddp import RandomIdentitySampler_DDP
import torch.distributed as dist
from .occ_duke import OCC_DukeMTMCreID
from .vehicleid import VehicleID
from .veri import VeRi
from .sibenik import SibenikVesselReID

__factory = {
    'market1501': Market1501,
    'dukemtmc': DukeMTMCreID,
    'msmt17': MSMT17,
    'occ_duke': OCC_DukeMTMCreID,
    'veri': VeRi,
    'VehicleID': VehicleID,
    'SibenikVesselReID': SibenikVesselReID,
}

def train_collate_fn(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    """
    imgs, pids, camids, viewids , _ = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, viewids,

def val_collate_fn(batch):
    imgs, pids, camids, viewids, img_paths = zip(*batch)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids_batch = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, camids_batch, viewids, img_paths

def load_id_classes(labels_csv, names, pid2label):
    """Class index of each training label (list, length = number of train ids).

    Reads only the rows with split 'train' of a pid,split,cls CSV. 'bad unit' gives -1.
    Every raw train pid in pid2label must have a row, and every cls must be in names.
    """
    names = list(names)
    raw = {}
    with open(labels_csv, newline='') as fh:
        for row in csv.DictReader(fh):
            if row['split'] != 'train':
                continue   # VAL and TEST rows never reach training
            cls = row['cls']
            if cls == 'bad unit':
                raw[int(row['pid'])] = -1
            elif cls in names:
                raw[int(row['pid'])] = names.index(cls)
            else:
                raise ValueError('{}: unknown class {!r} for pid {}'.format(labels_csv, cls, row['pid']))
    missing = sorted(set(pid2label) - set(raw))
    assert not missing, '{}: {} train pids have no row, e.g. {}'.format(labels_csv, len(missing), missing[:10])
    id_classes = [None] * len(pid2label)
    for pid, label in pid2label.items():
        id_classes[label] = raw[pid]
    return id_classes


def make_dataloader(cfg):
    train_transforms = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
            T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
            T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
            RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
            # RandomErasing(probability=cfg.INPUT.RE_PROB, mean=cfg.INPUT.PIXEL_MEAN)
        ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    ])

    num_workers = cfg.DATALOADER.NUM_WORKERS

    dataset = __factory[cfg.DATASETS.NAMES](root=cfg.DATASETS.ROOT_DIR)

    # F3 clip-aware proxies and same-clip sampler: the clip index goes into the 4th field of the
    # train tuples (viewid, always 0 otherwise, read only with MODEL.SIE_VIEW). Off = no change.
    proxy_on = cfg.MODEL.CLIP_PROXY.WEIGHT > 0
    if proxy_on or cfg.DATALOADER.SAME_CLIP_NEG:
        from loss import clip_proxy
        assert cfg.MODEL.CLIP_PROXY.CLIP_TABLE, 'F3 needs MODEL.CLIP_PROXY.CLIP_TABLE'
        assert not cfg.MODEL.SIE_VIEW and not cfg.MODEL.DIST_TRAIN
        assert not cfg.DATALOADER.SAME_CLIP_NEG or 'triplet' in cfg.DATALOADER.SAMPLER, \
            'DATALOADER.SAME_CLIP_NEG needs a triplet sampler (DATALOADER.SAMPLER)'
        dataset.train, clip_names = clip_proxy.assign_clips(
            dataset.train, clip_proxy.load_clip_table(cfg.MODEL.CLIP_PROXY.CLIP_TABLE))

    train_set = ImageDataset(dataset.train, train_transforms)
    # F2 counterfactual distillation: the train tuple gets a 5th field, the collate function builds x_cf.
    cf_on = cfg.MODEL.CF_DISTILL.WEIGHT > 0
    train_collate = train_collate_fn
    if cf_on:
        assert not cfg.MODEL.DIST_TRAIN, 'F2 has no DDP version'
        from .cf_data import CFData, CFImageDataset, CFCollate
        train_set = CFImageDataset(dataset.train, train_transforms, CFData(cfg))
        train_collate = CFCollate(cfg)
    # Consistency loss (MODEL.BG_CONSIST): two views of each image (clean, forced swap). Off = nothing changes.
    consist_on = cfg.MODEL.BG_CONSIST.WEIGHT > 0
    if consist_on:
        assert not cf_on and not cfg.MODEL.DIST_TRAIN and not cfg.MODEL.SIE_CAMERA and not cfg.MODEL.SIE_VIEW
        assert cfg.INPUT.BG_SWAP.PROB == 0 and not cfg.INPUT.BG_SWAP.PROB_SCHEDULE, \
            'MODEL.BG_CONSIST swaps in view 2 only: set INPUT.BG_SWAP.PROB 0 and no PROB_SCHEDULE'
        assert not cfg.MODEL.CLASS_AUX.LABELS, 'MODEL.BG_CONSIST has no class-head version'
        from .two_view import TwoViewImageDataset, two_view_collate
        train_set = TwoViewImageDataset(dataset.train, train_transforms)
        train_collate = two_view_collate
    if cfg.INPUT.BG_SWAP.PROB_SCHEDULE:
        assert cfg.INPUT.BG_SWAP.PROB > 0, 'INPUT.BG_SWAP.PROB_SCHEDULE needs INPUT.BG_SWAP.PROB > 0'
    if cfg.INPUT.BG_SWAP.PROB > 0 or consist_on:   # F1 background swap, stage 2 only; off = no object, no random number
        from .bg_swap import BgSwap
        train_set.pre_transform = BgSwap(cfg)
        train_set.pre_transform.check_coverage([p for p, _, _, _ in dataset.train])
        train_set.pre_transform.reset_if_fresh(cfg.OUTPUT_DIR)
    train_set_normal = ImageDataset(dataset.train, val_transforms)
    proxy_data = None
    if proxy_on:   # proxy tables and the loader that builds the memory (test transform, no shuffle)
        proxy_data = clip_proxy.make_proxies(dataset.train) + (DataLoader(
            train_set_normal, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
            collate_fn=train_collate_fn),)
    num_classes = dataset.num_train_pids
    cam_num = dataset.num_train_cams
    view_num = dataset.num_train_vids
    # Class of each training label, or None when the class supervision is off.
    id_classes = None
    if cfg.MODEL.CLASS_AUX.LABELS:
        id_classes = load_id_classes(cfg.MODEL.CLASS_AUX.LABELS, cfg.MODEL.CLASS_AUX.NAMES,
                                     dataset.train_pid2label)
    assert id_classes is not None or not cfg.DATALOADER.CLASS_AWARE, \
        'DATALOADER.CLASS_AWARE needs MODEL.CLASS_AUX.LABELS'
    assert not (cfg.DATALOADER.CLASS_AWARE and cfg.DATALOADER.SAME_CLIP_NEG), \
        'DATALOADER.CLASS_AWARE and SAME_CLIP_NEG cannot both be on'

    if 'triplet' in cfg.DATALOADER.SAMPLER:
        if cfg.MODEL.DIST_TRAIN:
            print('DIST_TRAIN START')
            assert not cfg.DATALOADER.CLASS_AWARE, 'the class-aware sampler has no DDP version'
            mini_batch_size = cfg.SOLVER.STAGE2.IMS_PER_BATCH // dist.get_world_size()
            data_sampler = RandomIdentitySampler_DDP(dataset.train, cfg.SOLVER.STAGE2.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE)
            batch_sampler = torch.utils.data.sampler.BatchSampler(data_sampler, mini_batch_size, True)
            train_loader_stage2 = torch.utils.data.DataLoader(
                train_set,
                num_workers=num_workers,
                batch_sampler=batch_sampler,
                collate_fn=train_collate_fn,
                pin_memory=True,
            )
        else:
            if cfg.DATALOADER.CLASS_AWARE:
                sampler = ClassAwareIdentitySampler(dataset.train, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                                                    cfg.DATALOADER.NUM_INSTANCE, id_classes)
            elif cfg.DATALOADER.SAME_CLIP_NEG:
                sampler = SameClipIdentitySampler(dataset.train, cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                                                  cfg.DATALOADER.NUM_INSTANCE, cfg.DATALOADER.SAME_CLIP_PAIRS)
            else:
                sampler = RandomIdentitySampler(dataset.train, cfg.SOLVER.STAGE2.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE)
            train_loader_stage2 = DataLoader(
                train_set, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                sampler=sampler,
                num_workers=num_workers, collate_fn=train_collate
            )
    elif cfg.DATALOADER.SAMPLER == 'softmax':
        print('using softmax sampler')
        train_loader_stage2 = DataLoader(
            train_set, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
            collate_fn=train_collate
        )
    else:
        print('unsupported sampler! expected softmax or triplet but got {}'.format(cfg.SAMPLER))

    val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)

    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )
    train_loader_stage1 = DataLoader(
        train_set_normal, batch_size=cfg.SOLVER.STAGE1.IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
        collate_fn=train_collate_fn
    )
    # Read by train_clipreid.py (model prompts, class losses). An attribute keeps the
    # return tuple of the upstream callers unchanged.
    train_loader_stage2.id_classes = id_classes
    # (proxy_pid, proxy_clip, proxy_map, n_pids, n_clips, memory loader) with MODEL.CLIP_PROXY.WEIGHT > 0
    train_loader_stage2.proxy_data = proxy_data
    return train_loader_stage2, train_loader_stage1, val_loader, len(dataset.query), num_classes, cam_num, view_num
