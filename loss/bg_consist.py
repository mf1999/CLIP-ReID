"""Consistency loss between a clean view and a background-swapped view (MODEL.BG_CONSIST, v4.11 run).

Port of the Jensen-Shannon consistency loss of AugMix (Hendrycks et al., ICLR 2020).
Source: github.com/google-research/augmix, commit 9b9824c7c19bf7e72df2d085d97b99b3bfb00ba4,
file cifar.py, function train, lines 218-236:
  218-225  the clean and the augmented images go through the network in one batch (torch.cat),
           and torch.split cuts the logits again;
  233      the mixture is clamped to [1e-7, 1] and then the log is taken;
  234-236  12 x the mean of the KL divergences from the mixture to each posterior.
Cross-entropy runs on the clean logits only (line 225). Here the task losses of CLIP-ReID run
on view 1 only. This file holds only the consistency term.

Deviation from AugMix: AugMix has two augmented views and the clean view (3 posteriors, divisor 3).
We use the clean view and ONE swapped view (2 posteriors, divisor 2), to save GPU memory.
"""
import torch
import torch.nn.functional as F


def jsd(logits_clean, logits_aug):
    """Jensen-Shannon divergence of softmax(logits_clean) and softmax(logits_aug), batch mean.

    Gradient flows through both posteriors, as in AugMix. The result is 0 when both inputs are equal.
    """
    p_clean = F.softmax(logits_clean.float(), dim=1)
    p_aug = F.softmax(logits_aug.float(), dim=1)
    # Clamp the mixture to avoid an exploding KL divergence (cifar.py line 233)
    p_mixture = torch.clamp((p_clean + p_aug) / 2., 1e-7, 1).log()
    return (F.kl_div(p_mixture, p_clean, reduction='batchmean') +
            F.kl_div(p_mixture, p_aug, reduction='batchmean')) / 2.


def consistency(scores, n):
    """Mean JSD over the ID heads. `scores` is the list of ID logits of the 2n images
    (view 1 = the first n rows, view 2 = the last n rows). CLIP-ReID has two heads
    (classifier on the 768-d feature and classifier_proj on the 512-d feature)."""
    return sum(jsd(s[:n], s[n:]) for s in scores) / len(scores)


if __name__ == '__main__':   # self-check: JSD is 0 for equal inputs and positive otherwise
    x = torch.randn(8, 50)
    assert jsd(x, x).item() < 1e-6, jsd(x, x)
    assert jsd(x, torch.randn(8, 50)).item() > 1e-3
    assert abs(consistency([torch.cat([x, x]), torch.cat([x, x])], 8).item()) < 1e-6
    print('bg_consist self-check passed')
