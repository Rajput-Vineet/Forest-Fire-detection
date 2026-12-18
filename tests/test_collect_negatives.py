"""Tests for collect_negatives.py: which frames are kept from each video."""
import random

from collect_negatives import choose


def frames(n, fooled_at=()):
    """n frames, one a second; (seconds, fooled_fire, fooled_smoke, jpeg)."""
    return [(float(i), i in fooled_at, False, b"") for i in range(n)]


def test_train_keeps_every_fooling_frame_and_some_others():
    clip = frames(100, fooled_at={3, 10, 50})
    kept = choose(clip, "train", max_per_clip=150, min_random=20, rng=random.Random(0))
    seconds = [f[0] for f in kept]
    assert {3.0, 10.0, 50.0} <= set(seconds)   # all frames that fooled the model
    assert len(kept) == 3 + 20                  # plus min_random of the others
    assert seconds == sorted(seconds)           # in time order


def test_train_balances_others_against_many_fooling_frames():
    clip = frames(100, fooled_at=set(range(0, 80, 2)))  # 40 fooling frames
    kept = choose(clip, "train", max_per_clip=150, min_random=20, rng=random.Random(0))
    assert sum(f[1] for f in kept) == 40 and len(kept) == 80


def test_train_respects_the_cap():
    clip = frames(400, fooled_at=set(range(0, 400, 2)))  # 200 fooling frames
    kept = choose(clip, "train", max_per_clip=150, min_random=20, rng=random.Random(0))
    assert len(kept) == 150


def test_val_and_test_are_evenly_spaced_and_not_mined():
    clip = frames(301, fooled_at={1, 2, 3})
    for split in ("val", "test"):
        kept = choose(clip, split, max_per_clip=31, min_random=20, rng=random.Random(0))
        assert [f[0] for f in kept] == [float(i) for i in range(0, 301, 10)]


def test_short_val_clip_keeps_everything():
    clip = frames(12)
    assert choose(clip, "val", max_per_clip=150, min_random=20, rng=random.Random(0)) == clip
