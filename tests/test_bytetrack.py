import random

from roadwarden.bytetrack import ByteTrack


def run(frames, **kw):
    t = ByteTrack(track_high_thresh=0.3, track_low_thresh=0.1, new_track_thresh=0.4, track_buffer=30, **kw)
    return [[(k.id, k.idx, k.cls) for k in t.update(*(list(v) for v in zip(*f)) if f else ([], [], []))] for f in frames]


def box(x, y=100, w=60, h=60):
    return (x, y, x + w, y + h)


def test_same_id_through_a_gap_and_weak_boxes():
    f = [[(box(5 * i), 0.8, "car")] for i in range(60)]
    f[20:28] = [[]] * 8  # hidden completely
    f[40:50] = [[(box(5 * i), 0.15, "car")] for i in range(40, 50)]  # half hidden: low confidence only
    out = run(f)
    assert {t[0] for fr in out for t in fr} == {1}
    assert all(out[i] for i in range(40, 50)) and not any(out[20:28])


def test_weak_or_one_frame_boxes_never_start_a_track():
    assert not any(run([[]] + [[(box(5 * i), 0.35, "car")] for i in range(20)]))
    assert not any(run([[], [(box(0), 0.9, "car")], [], []]))


def test_crossing_vehicles_keep_their_ids():
    r = random.Random(0)
    f = []
    for i in range(80):
        two = [(box(8 * i, 100), 0.9, "car"), (box(640 - 8 * i, 125), 0.9, "bus")]
        r.shuffle(two)
        f.append(two)
    ids = {}
    for fr, src in zip(run(f), f):
        for i, k, cls in fr:
            assert src[k][2] == cls
            ids.setdefault(cls, set()).add(i)
    assert ids["car"] != ids["bus"] and all(len(v) == 1 for v in ids.values())


def test_forgotten_after_the_buffer():
    f = [[(box(0), 0.9, "car")]] * 5 + [[]] * 40 + [[(box(0), 0.9, "car")]] * 5
    assert {t[0] for fr in run(f) for t in fr} == {1, 2}
