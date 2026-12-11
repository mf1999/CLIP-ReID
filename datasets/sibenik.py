import glob
import re
import os.path as osp

from .bases import BaseImageDataset


class SibenikVesselReID(BaseImageDataset):
    """Šibenik harbour vessel ReID dataset (CLIP-ReID adapter).

    Built by the scripts of ``SibenikReID/`` (see ``SibenikReID/README.md``). The on-disk
    layout has four folders (bounding_box_train / val_query / test_query /
    bounding_box_test) mirroring ShipReID-2400. CLIP-ReID's dataloaders use a
    single train/query/gallery split, so we map:

        bounding_box_train -> train
        test_query         -> query   (val_query is unused by CLIP-ReID's
                                        single-query loaders)
        bounding_box_test  -> gallery (holds both val+test ids; val ids act as
                                        distractors for the test query, a valid
                                        ReID eval protocol)

    Single-camera caveat / eval protocol
    ------------------------------------
    Each identity is a (session, clip, track) tuple, so **every identity lives in
    exactly one camera/session** (verified: 0 ids span >1 camera in any split).
    The Market-1501 evaluator (``utils/metrics.py::eval_func``) discards, for each
    query, all gallery crops sharing the query's ``(pid, camid)`` — intended to force
    cross-camera matching. On single-camera data that would discard *every* true
    match, leaving ``num_valid_q == 0`` and tripping the assert
    "all query identities do not appear in gallery", crashing stage-2 at its first
    EVAL_PERIOD. To keep the stock evaluator untouched we instead give **query and
    gallery disjoint camids** (query -> 0, gallery -> 1) so the same-camera removal
    never fires and all true matches survive. Train keeps its real session camid
    (unused unless SIE_CAMERA is on — which must stay OFF here, since camera would
    otherwise leak identity). Query crops are guaranteed absent from the gallery
    (0 filename overlap), so there is no query-self-match to remove.

    Usage:
        DATASETS.NAMES ('SibenikVesselReID')
        DATASETS.ROOT_DIR '<repo>/SibenikReID'  # holds dataset/ + the scripts,
                                                # logs and model that made it

    Filenames follow ``([-\\d]+)_c(\\d+)`` where pid is a (session, clip, track)
    pseudo-identity and camid is the recording session index (1-5). No pid-range
    assertion (unlike VeRi/Market) — the identity count grows with the corpus.
    """

    # Relative to DATASETS.ROOT_DIR, which points at the repo's SibenikReID/
    # dir; the dataset sits beside the scripts/logs/model that produced it.
    dataset_dir = 'dataset'

    def __init__(self, root='', verbose=True, pid_begin=0, **kwargs):
        super(SibenikVesselReID, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'bounding_box_train')
        self.query_dir = osp.join(self.dataset_dir, 'test_query')
        self.gallery_dir = osp.join(self.dataset_dir, 'bounding_box_test')

        self._check_before_run()
        self.pid_begin = pid_begin
        train = self._process_dir(self.train_dir, relabel=True)
        # Disjoint camids for query (0) vs gallery (1): each identity is
        # single-camera, so the evaluator's same-camera removal would otherwise
        # discard every true match. See the class docstring.
        query = self._process_dir(self.query_dir, relabel=False, cam_override=0)
        gallery = self._process_dir(self.gallery_dir, relabel=False, cam_override=1)

        if verbose:
            print("=> SibenikVesselReID loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _check_before_run(self):
        for d in (self.dataset_dir, self.train_dir, self.query_dir, self.gallery_dir):
            if not osp.exists(d):
                raise RuntimeError("'{}' is not available".format(d))

    def _process_dir(self, dir_path, relabel=False, cam_override=None):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        pattern = re.compile(r'([-\d]+)_c(\d+)')

        pid_container = set()
        for img_path in sorted(img_paths):
            pid, _ = map(int, pattern.search(img_path).groups())
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        if relabel:
            # Raw pid -> training label. The class-aware sampler and the class losses
            # read this map (make_dataloader_clipreid.load_id_classes).
            self.train_pid2label = pid2label

        dataset = []
        for img_path in sorted(img_paths):
            pid, camid = map(int, pattern.search(img_path).groups())
            camid -= 1  # index starts from 0
            if cam_override is not None:
                camid = cam_override  # disjoint query/gallery camids (see docstring)
            if relabel:
                pid = pid2label[pid]
            dataset.append((img_path, self.pid_begin + pid, camid, 0))
        return dataset
