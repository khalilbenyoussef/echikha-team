"""On the PC: pack the chosen model for the boards.

  python make_bundle.py --weights best.pt --out bundle
Writes model.onnx (640, opset 12), a copy of best.pt (for NCNN export on the Pi), 100 test images, the benchmark
and info.json (parameters and GFLOPs), then bundle.zip.
"""
import argparse, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST = HERE.parents[1] / "data_local" / "underwater" / "test" / "images"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="bundle")
    ap.add_argument("--onnx", help="use this already exported ONNX instead of exporting again")
    ap.add_argument("--images", default=str(TEST))
    a = ap.parse_args()
    import thop, torch
    from ultralytics import YOLO
    out = Path(a.out).resolve()
    (out / "images").mkdir(parents=True, exist_ok=True)
    shutil.copy(a.weights, out / "model.pt")
    model = YOLO(str(out / "model.pt"))
    net = model.model.float().eval()
    macs, params = thop.profile(net, inputs=(torch.zeros(1, 3, 640, 640),), verbose=False)
    info = {"weights": str(a.weights), "names": model.names, "params_millions": round(params / 1e6, 3),
            "gmacs": round(macs / 1e9, 3), "gflops": round(2 * macs / 1e9, 3), "input": 640}
    if a.onnx:
        shutil.copy(a.onnx, out / "model.onnx")
    else:
        YOLO(str(out / "model.pt")).export(format="onnx", imgsz=640, opset=12, simplify=True, verbose=False)
    for p in sorted(Path(a.images).glob("*.jpg"))[::5][:100]:
        shutil.copy(p, out / "images" / p.name)
    shutil.copy(HERE / "board_bench.py", out)
    shutil.copy(HERE / "README.md", out)
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("params_millions", "gflops")}))
    print("written", shutil.make_archive(str(out), "zip", out))


if __name__ == "__main__":
    main()
