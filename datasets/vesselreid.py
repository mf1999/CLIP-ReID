# encoding: utf-8
"""
VesselReID Dataset
"""

import glob
import re
import os.path as osp

from .bases import BaseImageDataset
from collections import defaultdict


class VesselReID(BaseImageDataset):
    """
    VesselReID Dataset

    Dataset structure:
    VesselReID/
        normal_split/
            train/
            query/
            gallery/
        extra_split/
            train/
            query_val/
            gallery_val/
            query_test/
            gallery_test/

    Image naming: {vessel_id}_c{camera}_s{sequence}_{frame}_{00}.jpg
    Example: 0002_c1s1_000001_00.jpg
    """
    dataset_dir = 'VesselReID'

    def __init__(self, root='', verbose=True, pid_begin=0, **kwargs):
        super(VesselReID, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)

        # Use normal_split by default
        self.train_dir = osp.join(self.dataset_dir, 'normal_split', 'train')
        self.query_dir = osp.join(self.dataset_dir, 'normal_split', 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'normal_split', 'gallery')

        self._check_before_run()
        self.pid_begin = pid_begin

        train = self._process_dir(self.train_dir, relabel=True)
        query = self._process_dir(self.query_dir, relabel=False)
        gallery = self._process_dir(self.gallery_dir, relabel=False)

        if verbose:
            print("=> VesselReID loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path, relabel=False):
        """
        Parse directory and extract identities, cameras, and views

        Image naming format: {vessel_id}_c{camera}s{scene}_{frame}_{00}.jpg
        Example: 0002_c1s1_000001_00.jpg
        """
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        # Pattern: vessel_id, camera, scene/sequence info, frame
        pattern = re.compile(r'([-\d]+)_c(\d+)s(\d+)_')

        pid_container = set()
        for img_path in sorted(img_paths):
            match = pattern.search(img_path)
            if match is None:
                continue
            pid = int(match.group(1))
            if pid == -1:
                continue
            pid_container.add(pid)

        pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}

        dataset = []
        for img_path in sorted(img_paths):
            match = pattern.search(img_path)
            if match is None:
                continue
            pid = int(match.group(1))
            if pid == -1:
                continue

            camid = int(match.group(2)) - 1  # camera id, 0-indexed
            viewid = int(match.group(3)) - 1  # view/sequence id, 0-indexed

            if relabel:
                pid = pid2label[pid]

            dataset.append((img_path, pid, camid, viewid))

        return dataset
