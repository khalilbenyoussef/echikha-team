"""python test_retrain.py   (mixing rules only: no training, no ultralytics needed)"""
import tempfile
from pathlib import Path

import retrain


def folder(root, name, items):
    d = Path(root) / name
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir()
    for stem, content in items:
        (d / "images" / f"{stem}.jpg").write_bytes(content)
        (d / "labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    return d


def test_mix_repeats_feedback_to_its_share():
    t = tempfile.mkdtemp()
    train = folder(t, "train", [(f"t{i}", f"train{i}".encode()) for i in range(200)])
    fb = folder(t, "fb", [(f"f{i}", f"fb{i}".encode()) for i in range(40)])
    val = folder(t, "val", [(f"v{i}", f"val{i}".encode()) for i in range(10)])
    r = retrain.build_mixed([train], fb, val, Path(t) / "mix")
    assert r["original_images"] == 200 and r["feedback_frames"] == 40
    assert r["feedback_repeat"] == 1 and 0.1 < r["feedback_share"] < 0.2, r
    assert len(list((Path(t) / "mix" / "images").iterdir())) == 240
    assert len(list((Path(t) / "mix" / "labels").iterdir())) == 240


def test_too_few_frames_refused():
    t = tempfile.mkdtemp()
    train = folder(t, "train", [("a", b"1")])
    fb = folder(t, "fb", [(f"f{i}", f"fb{i}".encode()) for i in range(5)])
    val = folder(t, "val", [("v", b"v")])
    try:
        retrain.build_mixed([train], fb, val, Path(t) / "mix")
    except SystemExit as e:
        assert "at least 30" in str(e)
    else:
        raise AssertionError("should refuse")


def test_a_frame_that_is_also_a_validation_image_is_refused():
    t = tempfile.mkdtemp()
    train = folder(t, "train", [(f"t{i}", f"train{i}".encode()) for i in range(50)])
    fb = folder(t, "fb", [(f"f{i}", f"fb{i}".encode()) for i in range(40)])
    val = folder(t, "val", [("v0", b"fb7"), ("v1", b"other")])          # same bytes as feedback frame f7
    try:
        retrain.build_mixed([train], fb, val, Path(t) / "mix")
    except SystemExit as e:
        assert "identical to validation" in str(e)
    else:
        raise AssertionError("should refuse")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
