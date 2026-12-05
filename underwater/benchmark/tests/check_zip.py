"""Step-4 check of one result zip: one line per run json + problems (errors, missing metrics, submission check > 1 pt
or missing, UW-Aug proof missing, subset that removed nothing). Appends to <smoke dir>/step4_summary.tsv.
    python check_zip.py <zip> <label> <expected number of run jsons>"""
import json, re, sys, zipfile
from pathlib import Path
zp, label, expect_n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
z = zipfile.ZipFile(zp)
names = z.namelist()
runs = [n for n in names if re.search(r"_seed\d+\.json$", n) and "/jobs/" not in n]
out, bad = [], []
for n in runs:
    r = json.loads(z.read(n))
    if not isinstance(r, dict) or "val" not in r:
        continue
    s = r.get("coco_submission") or {}
    ua = r.get("uw_aug") or {}
    st = ua.get("stats") or {}
    samples = [x for x in names if "uw_aug_sample_" in x and f"seed{r['seed']}_" in x and x.startswith(n.split("/")[0] + "/")]
    sub = (r.get("subset_report") or {})
    row = [label, r["run_name"], f"job{r.get('job')}", f"seed{r['seed']}", str(r["ablation_id"]), f"val={r['val']['map']}",
           f"test={r['test']['map']}", f"coco_test={(s.get('pycocotools') or {}).get('map')}", f"diff={s.get('diff_pts')}",
           f"uwaug_calls={st.get('calls')}", f"samples={len(samples)}", f"subset={sub.get('train_after', '-')}/{sub.get('train_before', '-')}",
           f"cut={r.get('cut')}", f"errors={[e['stage'] for e in r['errors']]}"]
    out.append("\t".join(row))
    if r["errors"] or r["val"]["map"] is None or r["test"]["map"] is None: bad.append(f"{n}: errors/no metrics")
    if s.get("flag") or (s and "skipped" not in s and s.get("diff_pts") is None): bad.append(f"{n}: submission check {s.get('diff_pts')}")
    if not s: bad.append(f"{n}: no coco_submission")
    if r.get("aug") == "uw" and (not st.get("calls") or len(samples) < 6): bad.append(f"{n}: UW-Aug proof missing")
    if r.get("subset", "all") != "all" and not sub.get("removed"): bad.append(f"{n}: subset removed nothing")
if len(out) != expect_n: bad.append(f"expected {expect_n} run json(s), found {len(out)}")
with open(zp.parents[1] / "step4_summary.tsv", "a", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print("\n".join(out))
print("PROBLEMS: " + "; ".join(bad) if bad else "CHECK OK")
sys.exit(1 if bad else 0)
