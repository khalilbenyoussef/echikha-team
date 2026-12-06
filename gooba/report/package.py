"""Check the submission file and build the deliverables zip.

  python package.py --team NomEquipe --kaggle path/to/out [--kaggle path/to/second_out] [--annotations test/_annotations.coco.json]
Writes ~/Downloads/<team>_predictions.json and ~/Downloads/<team>_livrables.zip. Lists everything still missing.
"""
import argparse, json, re, shutil, sys, tempfile, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SECRET = re.compile(r"(api_key|apikey|tomtom_key|token|secret)[\"']?\s*[:=]\s*[\"'][A-Za-z0-9_\-]{16,}[\"']", re.I)


def check_predictions(path, annotations):
    rows = json.loads(Path(path).read_text())
    assert isinstance(rows, list) and rows, "the prediction file is empty or not a list"
    for r in rows:
        assert set(r) >= {"image_id", "category_id", "bbox", "score"}, "missing field"
        assert len(r["bbox"]) == 4 and r["bbox"][2] >= 0 and r["bbox"][3] >= 0, "bbox must be x, y, width, height"
        assert 0 <= r["score"] <= 1, "score out of range"
    images, cats = {r["image_id"] for r in rows}, sorted({r["category_id"] for r in rows})
    print(f"predictions: {len(rows)} boxes, {len(images)} images (test has 532), category ids {cats}")
    problems = [] if len(images) >= 525 else [f"only {len(images)} of 532 test images have predictions: check the id matching in the Kaggle log"]
    if annotations:
        value = coco_score(rows, json.loads(Path(annotations).read_text()))
        print(f"score against the annotations: mAP50-95 {value:.3f}")
        if value < 0.45:
            problems.append(f"mAP50-95 is {value:.3f}, expected about 0.57: ids or boxes are wrong, do not submit")
    else:
        problems.append("submission not scored against the COCO annotations (pass --annotations to be sure of the ids)")
    return problems


def coco_score(rows, gt):
    """mAP50-95 with the same scorer as the boards (needs ultralytics: run with the venv python)."""
    sys.path.insert(0, str(ROOT / "underwater" / "board"))
    from score import score
    sizes = {im["id"]: (im["width"], im["height"]) for im in gt["images"]}
    unknown = {r["image_id"] for r in rows} - set(sizes)
    assert not unknown, f"{len(unknown)} image ids are not in the annotation file"
    with tempfile.TemporaryDirectory() as tmp:
        lines, preds = {i: [] for i in sizes}, {str(i): [] for i in sizes}
        for x in gt["annotations"]:
            (bx, by, bw, bh), (w, h) = x["bbox"], sizes[x["image_id"]]
            lines[x["image_id"]].append(f"{x['category_id']} {(bx + bw / 2) / w} {(by + bh / 2) / h} {bw / w} {bh / h}")
        for i, text in lines.items():
            (Path(tmp) / f"{i}.txt").write_text(chr(10).join(text))
        for r in rows:
            bx, by, bw, bh = r["bbox"]
            preds[str(r["image_id"])].append([r["category_id"], r["score"], bx, by, bx + bw, by + bh])
        return score(preds, Path(tmp), {str(i): s for i, s in sizes.items()})["mAP50-95"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", required=True)
    ap.add_argument("--kaggle", action="append", required=True, help="downloaded out/ folder; give the FIRST (7-run) one first")
    ap.add_argument("--annotations")
    a = ap.parse_args()
    team = re.sub(r"[^A-Za-z0-9_\-]", "", a.team) or "Equipe"
    outs = [Path(p) for p in a.kaggle]
    down = Path.home() / "Downloads"
    missing = []

    pred = outs[0] / "TEAM_predictions.json"        # from the first run: the deployed model
    if pred.exists():
        missing += check_predictions(pred, a.annotations)
        shutil.copy(pred, down / f"{team}_predictions.json")
    else:
        missing.append("TEAM_predictions.json not found in the first folder")

    files = []                                       # (source, name inside the zip)
    for i, out in enumerate(outs, 1):
        for p in out.rglob("*"):
            if p.is_file() and (p.suffix in (".pt", ".onnx") and p.parent.name == "weights"
                                or p.name in ("results.json", "summary.md", "model_info.json", "versions.txt", "data_report.json", "class_balance.png")):
                files.append((p, f"resultats/run{i}/{p.relative_to(out).as_posix()}"))
    for ext, label in ((".pt", "weights .pt"), (".onnx", "model .onnx")):
        if not any(n.endswith(ext) for _, n in files):
            missing.append(f"no {label} in the Kaggle folders")
    skip = {"target", "__pycache__", "out", "data", "venv", "trt_cache", "results", "boards"}
    for folder in ("underwater", "agent", "mission_app", "report"):
        for p in (ROOT / folder).rglob("*"):
            rel = p.relative_to(ROOT)
            if p.is_file() and not skip & set(rel.parts[1:-1]) and p.name not in ("config.local.json", "rapport.html") \
                    and p.suffix in (".py", ".ipynb", ".json", ".md", ".rs", ".toml", ".js", ".html", ".css", ".txt"):
                files.append((p, "code/" + rel.as_posix()))
    for p in list((HERE / "boards").glob("*")) + list((HERE / "agent_out").glob("*")):
        files.append((p, f"mesures/{p.parent.name}/{p.name}"))
    if not any(n.startswith("mesures/boards/") for _, n in files):
        missing.append("no board measurements in report/boards/")
    for need in ("workflow.png", "pareto.png"):
        if not (HERE / "agent_out" / need).exists():
            missing.append(f"report/agent_out/{need} (run the agent on the trained weights)")
    report = HERE / "rapport.pdf"
    if report.exists():
        files.append((report, f"{team}_rapport.pdf"))
        html = (HERE / "rapport.html").read_text(encoding="utf-8")
        if 'class="todo"' in html or "[NOM" in html or "[MEMBRES" in html:
            missing.append("the report still has blanks (rebuild it after filling team.json and adding measurements)")
    else:
        missing.append("report/rapport.pdf (python build_report.py)")

    for p, name in files:
        if p.suffix in (".py", ".json", ".ipynb", ".js", ".txt", ".md", ".toml") and p.stat().st_size < 5e6:
            if SECRET.search(p.read_text(encoding="utf-8", errors="ignore")):
                sys.exit(f"STOP: {p} looks like it contains a key. Remove it before packaging.")
    zpath = down / f"{team}_livrables.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p, name in files:
            z.write(p, name)
    print(f"written {zpath} ({zpath.stat().st_size / 1e6:.1f} MB, {len(files)} files)")
    print("STILL MISSING OR UNCHECKED:" if missing else "complete.")
    for m in missing:
        print("  -", m)


if __name__ == "__main__":
    main()
