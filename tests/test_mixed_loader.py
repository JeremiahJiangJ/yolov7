# Weighted multi-source training data (utils/mixed_data.py): the sampler, the epoch size, schedules, and the training
# loader exactly as train.py builds it (create_mixed_dataloader).

import copy
import os
import types

import numpy as np
import pytest
import torch

from conftest import SOURCES, sample_boxes, unlabelled_objects
from utils.datasets import rebuild_loader
from utils.mixed_data import (MixedConfig, MixedSourceSampler, WeightSchedule, create_mixed_dataloader,
                              repeat_factors)

EPOCHS, EPOCH_SIZE, SEED = 6, 60, 7
OPT = types.SimpleNamespace(single_cls=False, train_cache_path=None)


def mixed_yaml(sources, **top):
    d = {'nc': 1, 'names': ['o'], 'resize': 'native', 'epoch_size': EPOCH_SIZE,
         'train_sources': [{'name': 'A', 'path': sources['A'], 'val': sources['A'], 'target': True, 'weight': 50},
                           {'name': 'B', 'path': sources['B'], 'weight': 30},
                           {'name': 'C', 'path': sources['C'], 'weight': 20}],
         'weight_schedule': {'mode': 'linear', 'points': [{'epoch': 4, 'weights': {'A': 20, 'B': 30, 'C': 50}}]}}
    d.update(top)
    return d


def source_of(path):
    return os.path.basename(path)[0]


def frame_of(path):
    return int(os.path.basename(path).split('_')[1].split('.')[0])


def read_epochs(loader, n):
    # as train.py: one pass over the loader per epoch
    return [[(imgs, targets, paths) for imgs, targets, paths, _ in loader] for _ in range(n)]


def build(data, hyp, workers, start_epoch=0):
    return create_mixed_dataloader(MixedConfig(copy.deepcopy(data)), 640, 8, 32, OPT, hyp=hyp, workers=workers,
                                   seed=SEED, epochs=EPOCHS, start_epoch=start_epoch)


@pytest.fixture(scope='module')
def run(sources):
    """6 epochs of the training loader, with mixup and paste-in turned up to exercise every partner path."""
    import yaml
    from conftest import ROOT
    with open(ROOT / 'data' / 'hyp.scratch.tiny.yaml') as f:
        hyp = yaml.safe_load(f)
    hyp.update(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mixup=0.3, paste_in=0.3)
    data = mixed_yaml(sources)
    loader, dataset = build(data, hyp, workers=2)
    return types.SimpleNamespace(data=data, hyp=hyp, loader=loader, dataset=dataset,
                                 epochs=read_epochs(loader, EPOCHS))


def test_samples_per_source_follow_the_weights(run):
    for e, ep in enumerate(run.epochs):
        n = {k: 0 for k in SOURCES}
        for _, _, paths in ep:
            for p in paths:
                n[source_of(p)] += 1
        expected = dict(zip(SOURCES, (int(c) for c in run.loader.sampler.counts(e))))
        assert n == expected, f'epoch {e}'
        assert sum(n.values()) == EPOCH_SIZE
        w = np.array(run.loader.sampler.schedule(e))
        assert np.allclose(np.array(list(n.values())) / EPOCH_SIZE, w, atol=1 / EPOCH_SIZE)


def test_linear_schedule_interpolates_then_holds(run):
    s = run.loader.sampler.schedule
    assert np.allclose(s(0), [0.5, 0.3, 0.2])
    assert np.allclose(s(2), [0.35, 0.3, 0.35])  # halfway to epoch 4
    assert np.allclose(s(4), [0.2, 0.3, 0.5]) and np.allclose(s(5), s(4))


def test_partners_stay_within_the_source(run):
    colours = {k: np.array(c)[::-1] for k, (_, c, _) in SOURCES.items()}  # RGB in the tensors
    leaks = 0
    for ep in run.epochs:
        for imgs, _, paths in ep:
            for b, p in enumerate(paths):
                im = imgs[b].numpy().transpose(1, 2, 0).astype(int)
                for other, c in colours.items():
                    if other != source_of(p) and (np.abs(im - c).max(2) <= 2).sum() > 50:
                        leaks += 1
    assert leaks == 0


def test_every_visible_object_has_a_label(run):
    checked = missing = 0
    for ep in run.epochs:
        for imgs, targets, _ in ep:
            for b in range(len(imgs)):
                im = imgs[b].numpy().transpose(1, 2, 0)
                c, m = unlabelled_objects(im, sample_boxes(targets[targets[:, 0] == b], im.shape), thr=120)
                checked, missing = checked + c, missing + m
    assert checked > 500 and missing == 0, f'{missing} of {checked} objects without a label'


def test_frames_of_a_source_are_used_equally_often(run):
    for k, (_, _, n) in SOURCES.items():
        used = [frame_of(p) for ep in run.epochs for _, _, paths in ep for p in paths if source_of(p) == k]
        c = np.bincount(used, minlength=n)
        assert c.max() - c.min() <= 1, f'{k}: {c}'


def test_same_seed_same_batches_whatever_the_workers(run, sources):
    loader0, _ = build(run.data, run.hyp, workers=0)
    for a_ep, b_ep in zip(run.epochs, read_epochs(loader0, EPOCHS)):
        for (ia, ta, pa), (ib, tb, pb) in zip(a_ep, b_ep):
            assert pa == pb and torch.equal(ia, ib) and torch.equal(ta, tb)


def test_resume_draws_the_same_batches(run):
    loader, _ = build(run.data, run.hyp, workers=2, start_epoch=3)
    for a_ep, b_ep in zip(run.epochs[3:], read_epochs(loader, EPOCHS - 3)):
        for (ia, ta, pa), (ib, tb, pb) in zip(a_ep, b_ep):
            assert pa == pb and torch.equal(ia, ib) and torch.equal(ta, tb)


def test_close_mosaic_rebuild_continues_the_draw(sources, hyp):
    """--close-mosaic: dataset.close_mosaic() + rebuild_loader(epoch=e) restarts the workers; epoch e is drawn from its
    start (prefetched batches neither skipped nor repeated) and samples are single crops."""
    data = mixed_yaml(sources)
    loader, dataset = build(data, hyp, workers=2)
    ref = [[p for _, _, paths in ep for p in paths] for ep in read_epochs(build(data, hyp, workers=0)[0], 4)]
    got = [[p for _, _, paths in ep for p in paths] for ep in read_epochs(loader, 2)]
    dataset.close_mosaic()
    loader = rebuild_loader(loader, epoch=2)
    assert not dataset.mosaic
    got += [[p for _, _, paths in ep for p in paths] for ep in read_epochs(loader, 2)]
    assert got == ref
    imgs, targets, paths, _ = next(iter(loader))
    for b in range(len(imgs)):  # a single crop of the sampled frame: only its own background colour (and grey pad)
        im = imgs[b].numpy().transpose(1, 2, 0)
        assert unlabelled_objects(im, sample_boxes(targets[targets[:, 0] == b], im.shape))[1] == 0


def test_proportional_sampling_uses_every_frame_once_per_epoch(sources, hyp):
    data = mixed_yaml(sources, sampling='proportional', epoch_size='total')
    data.pop('weight_schedule')
    loader, _ = build(data, hyp, workers=0)
    n = sum(v[2] for v in SOURCES.values())
    for e in range(2):
        draw = loader.sampler.draw(e)
        assert len(draw) == n and len({i for i, _ in draw}) == n


# ----------------------------------------------------------------------------------------------------------------------
# Sampler and config units (no images)
# ----------------------------------------------------------------------------------------------------------------------
def cfg(**over):
    d = {'nc': 1, 'names': ['o'],
         'train_sources': [{'name': 'A', 'path': 'a', 'val': 'a', 'target': True, 'weight': 60},
                           {'name': 'B', 'path': 'b', 'weight': 40}]}
    d.update(over)
    return MixedConfig(d)


@pytest.mark.parametrize('epoch_size, expected', [('total', 1500), (None, 1000 / 0.6), ('A', 1000 / 0.6),
                                                   ('B', 500 / 0.4), (777, 777)])
def test_epoch_size(epoch_size, expected):
    c = cfg(**({} if epoch_size is None else {'epoch_size': epoch_size}))
    sizes = [1000, 500]
    assert c.resolve_epoch_size(sizes, c.schedule(sizes, 10), 10) == int(round(expected))


def test_epoch_size_target_uses_the_mean_weight_over_a_schedule():
    c = cfg(weight_schedule={'mode': 'step', 'points': [{'progress': 0.5, 'weights': {'A': 20, 'B': 80}}]})
    sizes = [1000, 500]
    sch = c.schedule(sizes, 10)
    assert np.allclose(sch(4), [0.6, 0.4]) and np.allclose(sch(5), [0.2, 0.8])  # step at 50% of 10 epochs
    assert c.resolve_epoch_size(sizes, sch, 10) == round(1000 / 0.4)  # mean target weight (0.6 + 0.2) / 2


def test_schedule_validation():
    with pytest.raises(AssertionError, match='must list exactly'):  # a point must list every source
        WeightSchedule(['A', 'B'], [1, 1], {'points': [{'epoch': 2, 'weights': {'A': 1}}]}, 10)
    with pytest.raises(AssertionError, match='strictly increasing'):  # points must move forward
        WeightSchedule(['A', 'B'], [1, 1], {'points': [{'epoch': 0, 'weights': {'A': 1, 'B': 1}}]}, 10)


def sampler(rank=-1, world_size=1, repeat=None, sizes=(30, 20)):
    names = ['A', 'B']
    sch = WeightSchedule(names, [3, 2])
    offsets = [0, sizes[0]]
    return MixedSourceSampler(list(sizes), offsets, names, sch, 50, rank=rank, world_size=world_size, seed=1,
                              repeat=repeat)


def test_ddp_ranks_split_the_epoch_without_overlap():
    full = sampler().draw(0)
    r0, r1 = list(sampler(rank=0, world_size=2)), list(sampler(rank=1, world_size=2))
    assert len(r0) == len(r1) == 25
    assert sorted(r0 + r1) == sorted(full)  # together exactly the single-process epoch


def test_streams_do_not_depend_on_the_other_sources_weights():
    # the same seed gives source A the same frames and augmentation seeds whatever B's weight
    names = ['A', 'B']
    a = MixedSourceSampler([30, 20], [0, 30], names, WeightSchedule(names, [1, 1]), 40, seed=3).draw(0)
    b = MixedSourceSampler([30, 20], [0, 30], names, WeightSchedule(names, [1, 3]), 80, seed=3).draw(0)
    assert sorted(x for x in a if x[0] < 30) == sorted(x for x in b if x[0] < 30)


def test_repeat_factors():
    # class 1 in 1 of 100 frames, threshold 0.04: r = sqrt(0.04 / 0.01) = 2; frames without a rare class keep 1
    frames = [np.array([0])] * 99 + [np.array([0, 1])]
    r = repeat_factors(frames, 0.04)
    assert np.allclose(r[:99], 1) and np.isclose(r[99], 2)
    assert np.allclose(repeat_factors(frames, 0), 1)


def test_repeat_factor_stream_repeats_rare_frames():
    r = np.ones(30)
    r[0] = 3.0  # frame 0 three times per pass
    s = sampler(repeat=[r, None])
    a_frames = [i for i, _ in s.draw(0) + s.draw(1) + s.draw(2) if i < 30]
    c = np.bincount(a_frames, minlength=30)
    assert c[0] >= 2.5 * c[1:].mean()


def test_jpeg_settings_per_source_with_top_level_default(sources):
    d = mixed_yaml(sources, jpeg_prob=0.3)
    d['train_sources'][1].update(jpeg_prob=1.0, jpeg_quality=[20, 40])
    d['train_sources'][2].update(jpeg_quality=50)
    cfg = MixedConfig(d)
    assert [(s.jpeg_prob, s.jpeg_quality) for s in cfg.sources] == [(0.3, (30, 95)), (1.0, (20, 40)), (0.3, (50, 50))]
    assert [s.jpeg_stage for s in cfg.sources] == ['sample'] * 3  # default: once on the final sample
    d = mixed_yaml(sources, jpeg_prob=0.3, jpeg_stage='image')
    d['train_sources'][1].update(jpeg_stage='Sample')
    assert [s.jpeg_stage for s in MixedConfig(d).sources] == ['image', 'sample', 'image']
    for bad in ({'jpeg_prob': 1.5}, {'jpeg_quality': [60, 40]}, {'jpeg_quality': [0, 40]}, {'jpeg_quality': [1, 2, 3]},
                {'jpeg_stage': 'mosaic'}):
        d = mixed_yaml(sources)
        d['train_sources'][1].update(bad)
        with pytest.raises(AssertionError, match='train_sources "B": jpeg_'):
            MixedConfig(d)


def test_jpeg_compression_only_in_training_and_only_where_set(sources, hyp):
    import random
    from utils.datasets import LoadImagesAndLabels, jpeg_compress, load_image
    plain = LoadImagesAndLabels(sources['A'], 640, 4, augment=True, hyp=hyp, resize='native')
    kw = dict(augment=True, hyp=hyp, resize='native', jpeg_prob=1.0, jpeg_quality=[10, 10])
    per_image = LoadImagesAndLabels(sources['A'], 640, 4, jpeg_stage='image', **kw)
    per_sample = LoadImagesAndLabels(sources['A'], 640, 4, **kw)  # the default stage
    a, b = load_image(plain, 0)[0], load_image(per_image, 0)[0]
    # validation never compressed, at either stage: the val samples equal those of a source without jpeg_prob
    clean_val = LoadImagesAndLabels(sources['A'], 640, 4, augment=False, hyp=hyp, resize='native')
    for stage in ('sample', 'image'):
        val = LoadImagesAndLabels(sources['A'], 640, 4, augment=False, hyp=hyp, resize='native', jpeg_prob=1.0,
                                  jpeg_stage=stage)
        assert all(torch.equal(val[i][0], clean_val[i][0]) for i in range(2)), stage
    assert b.shape == a.shape and b.dtype == np.uint8 and not np.array_equal(a, b)
    assert np.array_equal(b, jpeg_compress(a, 10))  # jpeg_stage image: quality 10, exactly the re-encoded frame
    assert np.abs(jpeg_compress(a, 95).astype(int) - a).mean() < np.abs(b.astype(int) - a).mean()
    # jpeg_stage sample: loaded images untouched, the final training sample (after mosaic etc.) compressed once
    assert np.array_equal(load_image(per_sample, 0)[0], a)

    def sample(d):
        random.seed(3)
        np.random.seed(3)
        return d[0][0].numpy().transpose(1, 2, 0)[:, :, ::-1]  # CHW RGB -> HWC BGR
    clean, comp = sample(plain), sample(per_sample)
    assert np.array_equal(comp, jpeg_compress(np.ascontiguousarray(clean), 10))


# ----------------------------------------------------------------------------------------------------------------------
# val_policy: which sources' val sets decide fitness, and how
# ----------------------------------------------------------------------------------------------------------------------
def policy_cfg(policy, target_val=None):
    d = {'nc': 1, 'names': ['o'], 'val_policy': policy,
         'train_sources': [{'name': 'T', 'path': 't', 'target': True, 'weight': 10,
                            **({'val': target_val} if target_val else {})},
                           {'name': 'A', 'path': 'a', 'val': 'a', 'weight': 50},
                           {'name': 'B', 'path': 'b', 'val': 'b', 'weight': 40},
                           {'name': 'C', 'path': 'c', 'weight': 0}]}
    return MixedConfig(d)


def test_val_policy_parsing():
    c = policy_cfg({'sources': ['A', 'B']})  # the target needs no val of its own
    assert [s.name for s in c.fitness_sources] == ['A', 'B'] and c.val_policy.combine == 'mean'
    assert c.val_policy.source_weights() == [0.5, 0.5]
    c = policy_cfg({'sources': ['A', 'B'], 'combine': 'geomean', 'weights': {'A': 3, 'B': 1}})
    assert c.val_policy.source_weights() == [0.75, 0.25]
    c = policy_cfg({'sources': ['A', 'B'], 'weights': 'count'})
    assert c.val_policy.source_weights({'A': 18490, 'B': 2167}) == pytest.approx([18490 / 20657, 2167 / 20657])
    assert [s.name for s in cfg().fitness_sources] == ['A']  # no val_policy: the target
    for bad, msg in (({'sources': ['A', 'X']}, 'no train_source named'), ({'sources': ['A', 'C']}, 'no val set'),
                     ({'sources': ['A'], 'combine': 'median'}, 'combine must be'),
                     ({'sources': ['A', 'B'], 'combine': 'min', 'weights': {'A': 1, 'B': 1}}, 'weights apply'),
                     ({'sources': ['A', 'B'], 'weights': {'A': 1}}, 'exactly the sources'),
                     ({'sources': []}, 'non-empty'), ({'sources': ['A'], 'what': 1}, 'unknown keys')):
        with pytest.raises(AssertionError, match=msg):
            policy_cfg(bad)
    with pytest.raises(AssertionError, match='needs a val path'):  # no val_policy: the target needs a val
        MixedConfig({'nc': 1, 'names': ['o'], 'train_sources': [{'name': 'T', 'path': 't', 'target': True,
                                                                 'weight': 1}]})


def test_combine_fitness_and_pooled_metrics():
    from utils.metrics import combine_fitness, pooled_metrics
    assert combine_fitness([0.6, 0.2], [0.5, 0.5]) == pytest.approx(0.4)
    assert combine_fitness([0.6, 0.2], [0.5, 0.5], 'geomean') == pytest.approx((0.6 * 0.2) ** 0.5)
    assert combine_fitness([0.6, 0.2], [0.9, 0.1], 'min') == pytest.approx(0.2)
    assert combine_fitness([0.6, 0.2], [0.75, 0.25]) == pytest.approx(0.5)
    # a big, easy val set and a small, hard one: pooled follows the big one, the mean weighs both equally
    rng = np.random.default_rng(0)

    def stats(n, hit):  # n targets of class 0, n predictions of which a share `hit` is correct
        tp = np.repeat((rng.random(n) < hit)[:, None], 10, 1)
        return [tp, rng.random(n), np.zeros(n), np.zeros(n)]
    big, small = stats(2000, 0.9), stats(100, 0.3)
    m_big, maps, _ = pooled_metrics([big], 1)
    m_small = pooled_metrics([small], 1)[0]
    m_pool = pooled_metrics([big, small], 1)[0]
    assert m_small[2] < m_pool[2] < m_big[2] and m_pool[2] - m_small[2] > 2 * (m_big[2] - m_pool[2])
    assert maps[0] == pytest.approx(m_big[3])
    assert pooled_metrics([], 1)[0] == (0.0, 0.0, 0.0, 0.0)


def test_fitness_smoother_windows():
    from utils.metrics import FitnessSmoother
    # a lone spike (epoch 2) loses to a good stretch; within the best window, its best epoch is picked
    fit = [0.1, 0.2, 0.9, 0.2, 0.3, 0.5, 0.55, 0.6, 0.58, 0.57]
    s = FitnessSmoother(3)
    out = [s.update(e, f) for e, f in enumerate(fit)]
    assert out[0] is None and out[1] is None  # no partial windows
    assert out[2]['window'] == (0, 2) and out[2]['pick'] == 2 and out[2]['improved']
    assert s.best['window'] == (7, 9) and s.best['pick'] == 7  # mean 0.583 beats 0.433 around the spike
    assert s.best['mean'] == pytest.approx(np.mean(fit[7:10]))
    assert s.keep() == {7, 8, 9}
    # the state survives a resume
    t = FitnessSmoother(3, s.state())
    assert t.best == s.best and t.hist == s.hist
    # windows never span the --close-mosaic switch; a short close-mosaic segment is one window at the final epoch
    s = FitnessSmoother(3)
    for e, f in enumerate([0.5, 0.5, 0.5, 0.5]):
        s.update(e, f, 0)
    assert s.update(4, 0.9, 1) is None  # epochs 2-4 span the switch: no window
    w = s.update(5, 0.9, 1, final=True)  # the close-mosaic segment (4-5): one shorter window at the end
    assert w['window'] == (4, 5) and w['improved'] and s.best['pick'] in (4, 5)
    # fewer validated epochs than the window (e.g. --notest): the best single epoch
    s = FitnessSmoother(5)
    s.update(0, 0.3)
    assert s.update(1, 0.4, final=True) is None and s.fallback() == 1
    with pytest.raises(AssertionError):
        FitnessSmoother(1)
    assert policy_cfg({'sources': ['A'], 'smooth': 5}).val_policy.smooth == 5
    with pytest.raises(AssertionError, match='smooth is a window'):
        policy_cfg({'sources': ['A'], 'smooth': 1})


def test_check_dataset_names_every_missing_path(tmp_path):
    """'Dataset not found' says which source and key point where (upstream: val only, no path in the error)."""
    from utils.general import check_dataset
    ok = str(tmp_path)
    check_dataset({'train': ok, 'val': ok})
    with pytest.raises(FileNotFoundError, match=r'train: /no/train; val: /no/val'):
        check_dataset({'train': '/no/train', 'val': [ok, '/no/val']})
    data = {'val': ok, 'train_sources': [
        {'name': 'camA', 'path': ok, 'val': '/no/camA_val', 'test': '/no/test'},  # test: a warning only
        {'name': 'open', 'type': 'curated', 'root': '/no/curated', 'val': True, 'tile_cache': ok}]}
    with pytest.raises(FileNotFoundError) as e:
        check_dataset(data)
    assert str(e.value) == 'Dataset not found: source camA: val: /no/camA_val; source open: root: /no/curated'
    with pytest.raises(FileNotFoundError, match='relative to the current folder'):
        check_dataset({'train': ok, 'val': 'no/such/val'})
