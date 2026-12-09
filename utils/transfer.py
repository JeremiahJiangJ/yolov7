# --transfer-head (train.py, train_aux.py): start the detection head from a checkpoint trained with other classes.
#
# The stock loader keeps a checkpoint's head only when its shapes match the new model (same nc), and then by class
# index, whatever the class names; with another nc the whole head starts fresh. --transfer-head instead copies, at
# every level and for every anchor:
#   - the box (x, y, w, h) and objectness outputs: they are class-agnostic, so "where is an object" carries over;
#   - the class outputs of mapped classes: old class -> new class, by identical names, plus --class-map OLD=NEW pairs
#     (names or indices; e.g. a 1-class 'vehicle' model into class 'car' of a 6-class model). One old class may start
#     several new ones (vehicle=car vehicle=truck: subclasses of a pretrained parent class); each new class has at
#     most one source. Many pairs: a yaml file instead, --class-map map.yaml with {old: new} or {old: [new, ...]};
# in the output convolutions (m, and m2 of IAuxDetect) and the ImplicitM scales (im); ImplicitA (ia) and, unless new
# anchors are given (--cfg / hyp anchors), the anchors are copied whole. Unmapped new classes keep the fresh
# initialisation (prior bias). The detection layer types, levels, anchors per level and input channels must match.

from pathlib import Path

import torch
import yaml

HEADS = ('Detect', 'IDetect', 'IAuxDetect')


def _index(x, names, what):
    x = x.strip()
    if x in names:
        return names.index(x)
    if x.isdigit() and int(x) < len(names):
        return int(x)
    raise ValueError(f'--class-map: {x!r} is not a {what} class name or index ({what} classes: {names})')


def map_pairs(items):
    """--class-map arguments -> [(old, new), ...] strings: OLD=NEW pairs, or yaml files {old: new} / {old: [new, ...]}."""
    pairs = []
    for it in items or []:
        if it.endswith(('.yaml', '.yml')) and '=' not in it:
            with open(it) as f:
                d = yaml.safe_load(f) or {}
            if not isinstance(d, dict):
                raise ValueError(f'--class-map {it}: expected a mapping {{old: new}} or {{old: [new, ...]}}')
            for o, ns in d.items():
                for n in ns if isinstance(ns, list) else [ns]:
                    pairs.append((str(o), str(n)))
        elif '=' in it:
            pairs.append(tuple(it.split('=', 1)))
        else:
            raise ValueError(f'--class-map takes OLD=NEW pairs or a .yaml file, got {it!r}')
    return pairs


def class_map(old_names, new_names, items=None):
    """{new class index: old class index}: identical names, then the --class-map pairs (names or indices), which
    replace the source of their new class. One old class can be the source of several new classes."""
    m = {new_names.index(n): i for i, n in enumerate(old_names) if n in new_names}
    for o, n in map_pairs(items):
        m[_index(n, new_names, 'new')] = _index(o, old_names, 'checkpoint')
    return m


def _copy(dst, src, na, cmap, dim):
    # dst / src: tensors with na * (5 + nc) outputs along dim; copies box + objectness and the mapped classes
    d = dst.data.movedim(dim, 0)
    s = src.data.to(d.device, d.dtype).movedim(dim, 0)
    d = d.view(na, -1, *d.shape[1:])
    s = s.view(na, -1, *s.shape[1:])
    d[:, :5] = s[:, :5]
    for n, o in cmap.items():
        d[:, 5 + n] = s[:, 5 + o]


def transfer_head(model, ckpt_model, cmap, copy_anchors=True):
    """Copy the detection head of ckpt_model into model (see the module comment). Returns a report line."""
    d, s = model.model[-1], ckpt_model.model[-1]
    if type(d).__name__ not in HEADS or type(d) is not type(s):
        raise ValueError(f'--transfer-head: detection layers {type(s).__name__} (checkpoint) and {type(d).__name__} '
                         f'(model) must be the same, one of {HEADS}')
    if (d.nl, d.na) != (s.nl, s.na):
        raise ValueError(f'--transfer-head: the checkpoint head has {s.nl} levels x {s.na} anchors, the model '
                         f'{d.nl} x {d.na}')
    convs = [(d.m, s.m)] + ([(d.m2, s.m2)] if hasattr(d, 'm2') else [])
    for dm, sm in convs:
        for a, b in zip(dm, sm):
            if a.in_channels != b.in_channels:
                raise ValueError(f'--transfer-head: head input channels differ ({b.in_channels} in the checkpoint, '
                                 f'{a.in_channels} in the model): not the same architecture')
    if any(not 0 <= n < d.nc for n in cmap) or any(not 0 <= o < s.nc for o in cmap.values()):
        raise ValueError(f'--transfer-head: class map {cmap} out of range (checkpoint nc {s.nc}, model nc {d.nc})')
    with torch.no_grad():
        for dm, sm in convs:
            for a, b in zip(dm, sm):
                _copy(a.weight, b.weight, d.na, cmap, 0)
                _copy(a.bias, b.bias, d.na, cmap, 0)
        for a, b in zip(getattr(d, 'im', []), getattr(s, 'im', [])):
            _copy(a.implicit, b.implicit, d.na, cmap, 1)
        for a, b in zip(getattr(d, 'ia', []), getattr(s, 'ia', [])):
            a.implicit.copy_(b.implicit.to(a.implicit.device, a.implicit.dtype))
        if copy_anchors:
            d.anchors.copy_(s.anchors.to(d.anchors.device))
            d.anchor_grid.copy_(s.anchor_grid.to(d.anchor_grid.device))
    old = list(getattr(ckpt_model, 'names', [str(i) for i in range(s.nc)]))
    new = list(getattr(model, 'names', [str(i) for i in range(d.nc)]))
    mapped = ', '.join(f'{old[o]} -> {new[n]}' for n, o in sorted(cmap.items())) or 'none'
    fresh = [new[i] for i in range(d.nc) if i not in cmap]
    return (f'transfer-head: box + objectness copied ({d.nl} levels x {d.na} anchors'
            f'{", anchors" if copy_anchors else ", new anchors"}); classes copied: {mapped}'
            + (f'; new (fresh init): {", ".join(fresh)}' if fresh else ''))


def head_prefix(model):
    # state_dict key prefix of the detection layer, e.g. 'model.77.'
    return f'model.{len(model.model) - 1}.'
