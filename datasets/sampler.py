from torch.utils.data.sampler import Sampler
from collections import defaultdict
import copy
import random
import numpy as np

class RandomIdentitySampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.
    Args:
    - data_source (list): list of (img_path, pid, camid).
    - num_instances (int): number of instances per identity in a batch.
    - batch_size (int): number of examples in a batch.
    """

    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(list) #dict with list value
        #{783: [0, 5, 116, 876, 1554, 2041],...,}
        for index, (_, pid, _, _) in enumerate(self.data_source):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())

        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length



class ClassAwareIdentitySampler(Sampler):
    """P x K sampler with one vessel class in each batch when possible.

    The rule:
    - Make the K-crop chunks of each identity exactly as RandomIdentitySampler does
      (the same random draws in the same order).
    - For each batch, draw a class with a probability proportional to the number of
      its identities that still have unused chunks. Take P distinct identities of that
      class at random. If the class has fewer than P available identities, take all of
      them and fill the rest the same way from another class (a new draw among the
      classes not used yet in this batch). Thus a batch has one class when possible,
      else two (rarely more).
    - Unlabelled identities (class -1, 'bad unit') are one more sampling group.
    - Stop when fewer than P identities with unused chunks remain, as the original.
    A batch is P*K consecutive indices, so the DataLoader cuts the flat list at the
    batch borders. Randomness comes from Python random and np.random, as the original.

    Args:
    - data_source (list): list of (img_path, pid, camid, viewid), pid relabelled.
    - batch_size (int): P * K.
    - num_instances (int): K.
    - id_classes (list): class index of each relabelled pid (-1 = unlabelled).
    """

    def __init__(self, data_source, batch_size, num_instances, id_classes):
        assert batch_size % num_instances == 0, (batch_size, num_instances)
        self.base = RandomIdentitySampler(data_source, batch_size, num_instances)
        self.id_classes = id_classes
        self.num_pids_per_batch = self.base.num_pids_per_batch
        self.length = self.base.length

    def __iter__(self):
        base = self.base
        batch_idxs_dict = defaultdict(list)
        for pid in base.pids:
            idxs = copy.deepcopy(base.index_dic[pid])
            if len(idxs) < base.num_instances:
                idxs = np.random.choice(idxs, size=base.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == base.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai = defaultdict(list)   # class -> pids with unused chunks
        for pid in base.pids:
            avai[self.id_classes[pid]].append(pid)
        n_avai = len(base.pids)
        final_idxs = []

        while n_avai >= self.num_pids_per_batch:
            need, used, selected = self.num_pids_per_batch, set(), []
            while need > 0:
                groups = [g for g in sorted(avai) if avai[g] and g not in used]
                g = random.choices(groups, weights=[len(avai[g]) for g in groups])[0]
                take = random.sample(avai[g], min(need, len(avai[g])))
                selected += take
                need -= len(take)
                used.add(g)
            for pid in selected:
                final_idxs.extend(batch_idxs_dict[pid].pop(0))
                if len(batch_idxs_dict[pid]) == 0:
                    avai[self.id_classes[pid]].remove(pid)
                    n_avai -= 1

        return iter(final_idxs)

    def __len__(self):
        return self.length


class SameClipIdentitySampler(Sampler):
    """P x K sampler that puts identities of one clip together (F3 same-clip negatives).

    The rule:
    - Make the K-crop chunks of each identity exactly as RandomIdentitySampler does
      (the same random draws in the same order).
    - The clip of an identity is its clip with the most crops (viewid of the train tuple =
      clip index, set by clip_proxy.assign_clips).
    - For each batch, draw up to `clip_pairs` different clips that have two or more
      identities with unused chunks (probability proportional to that number) and take two
      random identities of each. Fill the other places of the P with random identities that
      have unused chunks, as RandomIdentitySampler.
    - Stop when fewer than P identities with unused chunks remain, as the original.
    So every identity gets as many batches per epoch as chunks, as with the original. The
    pairs are rarer at the end of an epoch, when the identities of crowded clips are used up.

    Args:
    - data_source (list): list of (img_path, pid, camid, clip), pid relabelled.
    - batch_size (int): P * K.
    - num_instances (int): K.
    - clip_pairs (int): clips with two identities in each batch.
    """

    def __init__(self, data_source, batch_size, num_instances, clip_pairs):
        assert batch_size % num_instances == 0, (batch_size, num_instances)
        self.base = RandomIdentitySampler(data_source, batch_size, num_instances)
        self.num_pids_per_batch = self.base.num_pids_per_batch
        assert 2 * clip_pairs <= self.num_pids_per_batch, (clip_pairs, self.num_pids_per_batch)
        self.clip_pairs = clip_pairs
        self.length = self.base.length
        crops = defaultdict(lambda: defaultdict(int))   # pid -> clip -> crops
        for _, pid, _, clip in data_source:
            crops[pid][clip] += 1
        self.pid_clip = {pid: max(sorted(c), key=c.get) for pid, c in crops.items()}

    def __iter__(self):
        base = self.base
        batch_idxs_dict = defaultdict(list)
        for pid in base.pids:
            idxs = copy.deepcopy(base.index_dic[pid])
            if len(idxs) < base.num_instances:
                idxs = np.random.choice(idxs, size=base.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == base.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(base.pids)
        by_clip = defaultdict(list)   # clip -> pids with unused chunks
        for pid in avai_pids:
            by_clip[self.pid_clip[pid]].append(pid)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected = []
            for _ in range(self.clip_pairs):
                clips = [c for c in sorted(by_clip) if len(by_clip[c]) >= 2
                         and not set(by_clip[c]) & set(selected)]
                if not clips:
                    break
                c = random.choices(clips, weights=[len(by_clip[c]) for c in clips])[0]
                selected += random.sample(by_clip[c], 2)
            rest = [p for p in avai_pids if p not in selected]
            selected += random.sample(rest, self.num_pids_per_batch - len(selected))
            for pid in selected:
                final_idxs.extend(batch_idxs_dict[pid].pop(0))
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)
                    by_clip[self.pid_clip[pid]].remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length


if __name__ == '__main__':
    # Self-check on the real train set (CPU):
    #   cd CLIP-ReID && python -m datasets.sampler <dataset root> <classes csv>
    import sys
    from collections import Counter
    from config import cfg
    from datasets.sibenik import SibenikVesselReID
    from datasets.make_dataloader_clipreid import load_id_classes
    cfg.merge_from_file('configs/vessel/vit_clipreid_wide_b28_classaux_C.yml')
    ds = SibenikVesselReID(root=sys.argv[1], verbose=False)
    id_classes = load_id_classes(sys.argv[2], cfg.MODEL.CLASS_AUX.NAMES, ds.train_pid2label)
    bs, k = cfg.SOLVER.STAGE2.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE
    random.seed(1234)
    np.random.seed(1234)
    n_orig = len(list(RandomIdentitySampler(ds.train, bs, k)))
    idx = list(ClassAwareIdentitySampler(ds.train, bs, k, id_classes))
    assert len(idx) % bs == 0
    pid_of = [p for _, p, _, _ in ds.train]
    hist = Counter()
    for b in range(0, len(idx), bs):
        pids = [pid_of[i] for i in idx[b:b + bs]]
        assert len(set(pids)) == bs // k and all(pids.count(p) == k for p in set(pids)), pids
        assert all(pids[j] == pids[j - j % k] for j in range(bs))   # K consecutive crops per pid
        hist[len({id_classes[p] for p in set(pids)})] += 1
    n_batches = len(idx) // bs
    seen = {pid_of[i] for i in idx}
    print('classes per batch:', dict(sorted(hist.items())))
    print('one-class share: {:.1%}'.format(hist[1] / n_batches))
    print('epoch length: class-aware {} vs original {} ({:+.2%})'.format(len(idx), n_orig, len(idx) / n_orig - 1))
    print('pids seen: {}/{}'.format(len(seen), len(set(pid_of))))
    print('identities per class:', dict(sorted(Counter(id_classes).items())))
    assert abs(len(idx) / n_orig - 1) < 0.02 and len(seen) == len(set(pid_of))
    print('OK')
