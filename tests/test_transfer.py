# --transfer-head (utils/transfer.py): box / objectness and mapped class outputs of a checkpoint's head copied into a
# head with other classes, checked on the model outputs.

import pytest
import torch

from conftest import ROOT
from models.yolo import Model
from utils.torch_utils import intersect_dicts
from utils.transfer import class_map, head_prefix, transfer_head

CFG = str(ROOT / 'cfg' / 'training' / 'yolov7-tiny.yaml')


def model(nc, names, seed):
    torch.manual_seed(seed)
    m = Model(CFG, ch=3, nc=nc)
    m.names = names
    with torch.no_grad():  # a "trained" head: not the initialisation
        for p in m.model[-1].parameters():
            p.add_(torch.randn_like(p) * 0.1)
    return m.eval()


def transferred(old, new_nc, new_names, pairs=None):
    new = model(new_nc, new_names, seed=1)
    fresh = {k: v.clone() for k, v in new.state_dict().items()}
    sd = intersect_dicts(old.state_dict(), new.state_dict(), exclude=[head_prefix(new)])
    new.load_state_dict(sd, strict=False)
    cmap = class_map(old.names, new_names, pairs)
    report = transfer_head(new, old, cmap)
    return new.eval(), cmap, fresh, report


def raw(m, x):
    return m(x)[1]  # per level (bs, na, ny, nx, 5 + nc), before decoding


def test_one_class_into_six_by_map():
    old = model(1, ['vehicle'], seed=0)
    new, cmap, fresh, report = transferred(old, 6, ['a', 'b', 'car', 'd', 'e', 'f'], ['vehicle=car'])
    assert cmap == {2: 0} and 'vehicle -> car' in report and 'fresh init' in report
    x = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        for po, pn in zip(raw(old, x), raw(new, x)):
            torch.testing.assert_close(pn[..., :5], po[..., :5])  # box + objectness
            torch.testing.assert_close(pn[..., 5 + 2], po[..., 5 + 0])  # vehicle -> car
    head = head_prefix(new)
    for k, v in new.state_dict().items():  # unmapped classes keep the fresh initialisation
        if k.startswith(head) and ('.m.' in k or '.im.' in k) and v.dim() >= 1:
            dim = 1 if '.im.' in k else 0
            a, b = v.movedim(dim, 0).view(3, 11, -1), fresh[k].movedim(dim, 0).view(3, 11, -1)
            torch.testing.assert_close(a[:, 5 + 0], b[:, 5 + 0])
            torch.testing.assert_close(a[:, 5 + 5], b[:, 5 + 5])


def test_identical_names_and_index_map():
    old = model(6, ['a', 'b', 'car', 'd', 'e', 'f'], seed=0)
    assert class_map(old.names, ['car']) == {0: 2}  # six -> one, by name
    assert class_map(old.names, ['x'], ['2=0']) == {0: 2}  # by index
    assert class_map(['v', 'a'], ['a', 'v'], ['v=a']) == {0: 0, 1: 0}  # the pair replaces a's name match
    new, cmap, _, _ = transferred(old, 1, ['car'])
    x = torch.rand(1, 3, 96, 96)
    with torch.no_grad():
        for po, pn in zip(raw(old, x), raw(new, x)):
            torch.testing.assert_close(pn[..., :5], po[..., :5])
            torch.testing.assert_close(pn[..., 5], po[..., 5 + 2])


def test_errors():
    old = model(1, ['vehicle'], seed=0)
    with pytest.raises(ValueError, match='not a checkpoint class'):
        class_map(old.names, ['car'], ['truck=car'])
    with pytest.raises(ValueError, match='OLD=NEW pairs or a .yaml'):
        class_map(old.names, ['car'], ['vehicle'])
    torch.manual_seed(0)
    other = Model(str(ROOT / 'cfg' / 'deploy' / 'yolov7-tiny.yaml'), ch=3, nc=1)  # Detect, not IDetect
    with pytest.raises(ValueError, match='must be the same'):
        transfer_head(other, old, {0: 0})


def test_one_parent_into_several_subclasses_and_yaml_file(tmp_path):
    old = model(2, ['vehicle', 'person'], seed=0)
    f = tmp_path / 'map.yaml'
    f.write_text('vehicle: [car, truck]\nperson: pedestrian\n')
    new_names = ['car', 'truck', 'bus', 'pedestrian']
    assert class_map(old.names, new_names, ['vehicle=car', 'vehicle=truck']) == {0: 0, 1: 0}
    new, cmap, _, report = transferred(old, 4, new_names, [str(f)])
    assert cmap == {0: 0, 1: 0, 3: 1} and 'fresh init): bus' in report
    x = torch.rand(1, 3, 96, 96)
    with torch.no_grad():
        for po, pn in zip(raw(old, x), raw(new, x)):
            torch.testing.assert_close(pn[..., 5 + 0], po[..., 5 + 0])  # vehicle -> car
            torch.testing.assert_close(pn[..., 5 + 1], po[..., 5 + 0])  # vehicle -> truck
            torch.testing.assert_close(pn[..., 5 + 3], po[..., 5 + 1])  # person -> pedestrian
