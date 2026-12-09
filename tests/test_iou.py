# IoU helpers without .prod() reductions (utils/general.py: wh_prod): same values as the original .prod(2) versions.
# .prod over these broadcast tensors has no precompiled kernel on some new GPUs (B300, sm_103) and fails in NVRTC.

import re

import torch

from conftest import ROOT
from utils.general import box_iou, box_giou, box_ciou, box_diou, wh_iou


def boxes(n, seed):
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=g) * 100
    return torch.cat((xy, xy + torch.rand(n, 2, generator=g) * 50 + 0.5), 1)


def inter_prod(b1, b2):  # the original
    return (torch.min(b1[:, None, 2:], b2[:, 2:]) - torch.max(b1[:, None, :2], b2[:, :2])).clamp(0).prod(2)


def test_same_values_as_prod():
    b1, b2 = boxes(7, 0), boxes(5, 1)
    area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])  # noqa: E731
    inter = inter_prod(b1, b2)
    torch.testing.assert_close(box_iou(b1, b2), inter / (area(b1)[:, None] + area(b2) - inter), rtol=0, atol=0)
    wh1, wh2 = b1[:, 2:] - b1[:, :2], b2[:, 2:] - b2[:, :2]
    i = torch.min(wh1[:, None], wh2[None]).prod(2)
    torch.testing.assert_close(wh_iou(wh1, wh2), i / (wh1[:, None].prod(2) + wh2[None].prod(2) - i), rtol=0, atol=0)
    for f in (box_giou, box_ciou, box_diou):  # pairwise; the diagonal of identical sets is 1
        r = f(b1, b1)
        assert r.shape == (7, 7) and torch.allclose(r.diagonal(), torch.ones(7))
        assert (r <= 1 + 1e-6).all()


def test_no_prod_reductions_in_torch_code():
    for f in ('utils/general.py', 'utils/loss.py', 'utils/metrics.py', 'utils/autoanchor.py'):
        code = [ln for ln in (ROOT / f).read_text().splitlines() if not ln.lstrip().startswith('#')]
        hits = [ln for ln in code if re.search(r'(?<!np)\.prod\(', ln) and 'k.prod' not in ln]
        assert not hits, (f, hits)
