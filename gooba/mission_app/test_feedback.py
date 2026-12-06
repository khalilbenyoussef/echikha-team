"""python test_feedback.py"""
import sqlite3, tempfile
from pathlib import Path

import feedback

CLASSES = ["a", "b"]


def database(tmp):
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript("""create table frames(id integer primary key, raw text, width int, height int, verdict text);
        create table detections(id integer primary key, frame_id int, cls text, status text, x1 real, y1 real, x2 real, y2 real);""")
    for i, verdict in ((1, "complete"), (2, "complete"), (3, "missing"), (4, None)):
        (tmp / f"{i}.jpg").write_bytes(b"x")
        db.execute("insert into frames values(?,?,?,?,?)", (i, f"{i}.jpg", 100, 200, verdict))
    rows = [(1, "b", "confirmed"), (1, "a", "dismissed"), (2, "a", "pending"), (3, "a", "confirmed"), (4, "a", "confirmed")]
    for frame, cls, status in rows:
        db.execute("insert into detections(frame_id,cls,status,x1,y1,x2,y2) values(?,?,?,10,20,30,60)", (frame, cls, status))
    return db


def test_only_fully_checked_frames_and_confirmed_boxes():
    tmp = Path(tempfile.mkdtemp())
    r = feedback.export(database(tmp), tmp, tmp / "out", CLASSES, new_footage=True)
    assert r["exported"] == 1, r                       # 2 has an unjudged box, 3 misses an object, 4 was not checked
    assert (tmp / "out" / "labels" / "fb_1.txt").read_text() == "1 0.200000 0.200000 0.200000 0.200000\n"


def test_evaluation_images_are_never_exported():
    tmp = Path(tempfile.mkdtemp())
    r = feedback.export(database(tmp), tmp, tmp / "out", CLASSES, new_footage=False)
    assert r["exported"] == 0 and r["checked_frames"] == 1 and not (tmp / "out").exists()


def test_gate():
    assert feedback.promote(0.60, 0.61)[0]
    assert not feedback.promote(0.60, 0.602)[0]
    assert not feedback.promote(0.60, 0.55)[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
