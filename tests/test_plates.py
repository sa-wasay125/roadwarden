import numpy as np
import pytest
from roadwarden.plates import PlateRead, PlateVoter, fit, join_lines, repair


def test_repair_valid_plates_untouched():
    assert repair("MH12AB1234") == ("MH12AB1234", 0)
    assert repair("dl 3c af 0001") == ("DL3CAF0001", 0)
    assert repair("22BH1234AA") == ("22BH1234AA", 0)


def test_repair_swaps_lookalikes_only_where_format_demands():
    assert repair("MH12AB12O4") == ("MH12AB1204", 1)  # O in the number -> 0
    assert repair("GJ0lAB1234")[0] == "GJ01AB1234"
    assert repair("KA0SMB1234") == ("KA05MB1234", 1)  # S in the district -> 5
    assert repair("22BH12348A") == ("22BH1234BA", 1)


def test_repair_refuses_unknown_state_wrong_length_and_too_many_edits():
    assert repair("XX12AB1234") == (None, -1)
    assert repair("MH12")[0] is None and repair("MH12AB1234567")[0] is None
    # an extra glyph can't hide as a series letter I or O: series letters skip them
    assert repair("MH12AB12345")[0] is None


def test_series_skips_i_and_o_and_common_layout_wins_ties():
    assert repair("KL2OXP6219")[0] == "KL20XP6219"  # not district 2, series "OXP"
    assert repair("MH2IVV5690")[0] == "MH21VV5690"
    assert repair("DL3CAF1234") == ("DL3CAF1234", 0)  # real 1-digit district, 3-letter series stays
    assert repair("MHI2A8I2O4")[0] is None  # needs 4 swaps


def test_join_two_row_plate_top_row_first():
    res = [([[0, 40], [60, 40], [60, 70], [0, 70]], "AB1234", 0.9),
           ([[0, 0], [60, 0], [60, 30], [0, 30]], "MH12", 0.8)]
    r = join_lines(res)
    assert r.text == "MH12AB1234" and 0.8 < r.conf < 0.9


def _voter(texts, conf=0.9, **kw):
    v = PlateVoter(**kw)
    for t in texts:
        v.add(PlateRead(t, conf) if t else None)
    return v.verdict()


def test_voter_reads_when_frames_agree_and_fixes_single_frame_errors():
    v = _voter(["MH12AB1234", "MH12AB1Z34", "MH12A81234", "MH12AB1234", None])
    assert v.status == "read" and v.plate == "MH12AB1234"


def test_voter_abstains_on_too_few_or_disagreeing_reads():
    assert _voter(["MH12AB1234"]).status == "unread"
    v = _voter(["MH12AB1234", "MH12AB7834", "MH12AB5634", "MH12AB9034"])
    assert v.status == "unread" and "disagree" in v.reason
    assert _voter(["garbage", "XX", "", "MH12"]).status == "unread"


def test_voter_picks_layout_jointly_not_per_frame():
    # "BR4IBK4212" alone fits another valid layout (district 4, series IBK); the frames together don't
    v = _voter(["BR41BK4212", "BR41BK4212", "BR4IBK4212", "BR4IBK4212", "BR4BK4212", "BR41BK4212"])
    assert v.status == "read" and v.plate == "BR41BK4212"


def test_plate_reader_reads_largest_vehicles_and_attaches_per_track():
    import numpy as np

    from roadwarden.plates import PlateReader

    class Tr:
        def __init__(self, i, box, cls="car"):
            self.id, self.box, self.stable_cls = i, box, cls

    calls = []

    def det(frame, regions):
        calls.append(regions[0])
        x1, y1, x2, y2 = regions[0]
        return [((x1 + 10, y2 - 30, x1 + 60, y2 - 10), 0.9)]

    reader = PlateReader(det, lambda crop: PlateRead("MH12AB1234", 0.9), every=1, budget=1)
    frame = np.zeros((480, 640, 3), np.uint8)
    tracks = [Tr(1, (0, 0, 100, 60)), Tr(2, (200, 100, 400, 300)), Tr(3, (0, 0, 50, 20)),
              Tr(4, (300, 0, 600, 400), cls="person")]
    for i in range(4):
        reader.update(i, frame, tracks)
    assert len(calls) == 4 and all(c[0] < 200 for c in calls)  # only the biggest vehicle, track 2
    assert reader.verdict(2).plate == "MH12AB1234"
    assert reader.verdict(1).status == "unread" and reader.verdict(4).reason == "plate never in view"


def test_without_ocr_plates_are_still_found_for_blurring_but_never_read():
    from roadwarden.plates import PlateReader

    calls = []
    r = PlateReader(lambda *a: calls.append(a) or [], None)
    r.update(0, None, [object()])
    v = r.verdict(1)
    assert calls == [] and r.detector is not None and v.plate is None and v.reason == "plate reading is off"


def test_o_and_i_in_a_digit_place_are_not_a_guess():
    assert fit("GJO1AB1234", "LLDDLLDDDD") == ("GJ01AB1234", 1, 0)
    assert fit("GJ01AB12B4", "LLDDLLDDDD") == ("GJ01AB1284", 1, 1)  # a B could be a misread 8 or 3: still a guess
    v = PlateVoter(edit_decay=0.5)
    for _ in range(3):
        v.add(PlateRead("GJO1AB1234", 0.9))
    assert v.verdict().plate == "GJ01AB1234"


def test_plate_net_reads_a_drawn_plate_and_drops_reads_with_a_lost_digit():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    from roadwarden.plates import PlateNet, PlateReader

    net = PlateNet("weights/plate_ocr.onnx", "onnxruntime")
    im = np.full((110, 520, 3), 235, np.uint8)
    cv2.putText(im, "MH12AB1234", (22, 78), cv2.FONT_HERSHEY_DUPLEX, 2.2, (15, 15, 15), 5, cv2.LINE_AA)
    r = net(im)
    assert r.text == "MH12AB1234" and r.conf > 0.8
    assert net(im[:4]) is None
    assert net.LOST_DIGIT.match("KL84HPZ246") and not net.LOST_DIGIT.match("KL84HP2246")
    assert PlateReader(None, net).voter_kw == {"edit_decay": 0.5} and PlateReader(None, net, edit_decay=0.7).voter_kw == {"edit_decay": 0.7}
