"""Two views of each train image for MODEL.BG_CONSIST (v4.11 run).

View 1 = the normal train transform, no background swap.
View 2 = the normal train transform on the image after a forced background swap (probability 1).
A crop without a valid mask or donor gives a view 2 that is an independent clean augmentation.
"""
import torch

from .bases import ImageDataset, read_image


class TwoViewImageDataset(ImageDataset):
    """Item: (view 1, pid, camid, trackid, view 2, swapped). `pre_transform` is a BgSwap object."""

    def __getitem__(self, index):
        img_path, pid, camid, trackid = self.dataset[index]
        img = read_image(img_path)
        view1 = self.transform(img)
        out = self.pre_transform.swap_forced(img, img_path)
        return view1, pid, camid, trackid, self.transform(out), out is not img


def two_view_collate(batch):
    imgs, pids, camids, viewids, imgs2, swapped = zip(*batch)
    return (torch.stack(imgs, dim=0), torch.tensor(pids, dtype=torch.int64),
            torch.tensor(camids, dtype=torch.int64), torch.tensor(viewids, dtype=torch.int64),
            torch.stack(imgs2, dim=0), torch.tensor(swapped, dtype=torch.bool))
