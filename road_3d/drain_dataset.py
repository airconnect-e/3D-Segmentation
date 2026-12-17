"""Road Drain labels from Roboflow -> a YOLO segmentation dataset (for YOLO11-seg).

Reads the polygons straight from the Roboflow project (also from images still in annotation jobs, so nothing has to be
approved or added to a dataset version first), pairs them with the local frames the project was uploaded from, and
writes images/ + labels/ (one line per polygon: class x1 y1 x2 y2 ... normalised) and data.yaml.

Validation split by place, not at random: consecutive frames (2 m apart) show the same drain, so a random split would
test on pictures the model has nearly seen. Each clip's frames are cut into runs of --block frames and about --val of
the runs go to val.

The API key comes from %USERPROFILE%/.config/roboflow/config.json (roboflow login) and is never printed.

Missed drains: drain_candidates.py lists what a trained model finds outside the labels; after checking them by eye,
--extra <that folder> adds the accepted ones (review.json "accept") as polygons. Frames with "unsure" candidates are
never used as background; frames whose candidates were all rejected are used as background (hard negatives).
--keep-split <earlier dataset> keeps each frame in the split it had there (new frames go with their nearest neighbour
in the same clip), so an earlier model can be scored fairly on the new val set.

usage: drain_dataset.py <local frames folder> <out folder> [--project road-drain] [--val 0.2] [--background 0]
       [--annotations roboflow_annotations.json] [--extra candidates folder] [--keep-split earlier dataset folder]
"""
import argparse, json, os, random, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("frames", type=Path, help="folder with the uploaded frames, same file names (roboflow_drain_2m/images)")
ap.add_argument("out", type=Path)
ap.add_argument("--workspace", default="ace-5cyvb")
ap.add_argument("--project", default="road-drain")
ap.add_argument("--val", type=float, default=0.2, help="share of frame runs for validation")
ap.add_argument("--block", type=int, default=6, help="frames per run when splitting by place")
ap.add_argument("--background", type=int, default=0,
                help="also add this many frames that have no polygon, as 'nothing here' examples (only if every frame was looked at)")
ap.add_argument("--refresh", action="store_true", help="read the labels from Roboflow again instead of the saved copy")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--annotations", type=Path, help="use this saved copy of the Roboflow labels (default <out>/roboflow_annotations.json)")
ap.add_argument("--extra", type=Path, help="folder with candidates.json + review.json from drain_candidates.py")
ap.add_argument("--keep-split", type=Path, help="earlier dataset folder whose train/val split to keep")
args = ap.parse_args()

cache = args.annotations or args.out / "roboflow_annotations.json"
args.out.mkdir(parents=True, exist_ok=True)
if args.refresh or not cache.exists():
    cfg = json.load(open(Path.home() / ".config" / "roboflow" / "config.json"))
    ws = cfg.get("workspaces", {})
    key = next((w["apiKey"] for w in ws.values() if w.get("url") == args.workspace), None) or os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("no Roboflow key: run 'roboflow login' or set ROBOFLOW_API_KEY")
    import roboflow
    pr = roboflow.Roboflow(api_key=key).workspace(args.workspace).project(args.project)
    imgs = [r for page in pr.search_all(limit=250, fields=["id", "name", "annotations"]) for r in page]

    def fetch(r):
        url = f"https://api.roboflow.com/{args.workspace}/{args.project}/images/{r['id']}?api_key={key}"
        with urllib.request.urlopen(url, timeout=60) as f:
            a = json.load(f)["image"].get("annotation") or {}
        return {"id": r["id"], "name": r["name"], "width": a.get("width"), "height": a.get("height"),
                "polygons": [{"label": b["label"], "points": b["points"]} for b in a.get("boxes", []) if b.get("points")],
                "boxes_without_points": sum(1 for b in a.get("boxes", []) if not b.get("points"))}

    with_ann = [r for r in imgs if (r.get("annotations") or {}).get("count", 0) > 0]
    with ThreadPoolExecutor(8) as ex:
        recs = list(ex.map(fetch, with_ann))
    recs += [{"id": r["id"], "name": r["name"], "polygons": []} for r in imgs if r not in with_ann]
    cache.write_text(json.dumps(sorted(recs, key=lambda r: r["name"]), indent=0), encoding="utf-8")
    print(f"read {len(imgs)} images from Roboflow, {len(with_ann)} with labels")
recs = json.loads(cache.read_text(encoding="utf-8"))

classes = sorted({p["label"] for r in recs for p in r["polygons"]})
cid = {c: i for i, c in enumerate(classes)}
rnd = random.Random(args.seed)
no_bg, hard_neg = set(), set()
if args.extra:
    cands = {c["id"]: c for c in json.loads((args.extra / "candidates.json").read_text(encoding="utf-8"))}
    rev = json.loads((args.extra / "review.json").read_text(encoding="utf-8"))
    by_name = {r["name"]: r for r in recs}
    for i in rev["accept"]:
        c = cands[i]
        by_name[c["name"]]["polygons"].append({"label": classes[0], "points": c["points"], "source": "model, checked"})
    no_bg = {cands[i]["name"] for i in rev["accept"] + rev["unsure"]}
    hard_neg = {cands[i]["name"] for i in rev["reject"]} - no_bg
    print(f"added {len(rev['accept'])} checked polygons; {len(hard_neg)} frames with only rejected detections")
labelled = [r for r in recs if r["polygons"]]
empty = [r for r in recs if not r["polygons"] and r["name"] not in no_bg]
old = {}
if args.keep_split:
    for sp in ("train", "val"):
        old.update({f.name: sp for f in (args.keep_split / "images" / sp).iterdir()})
bg = [r for r in empty if r["name"] in old or r["name"] in hard_neg]  # earlier backgrounds still clean + hard negatives
rest = [r for r in empty if r not in bg]
bg += rnd.sample(rest, max(0, min(args.background - len(bg), len(rest))))
use = labelled + bg
missing = [r["name"] for r in use if not (args.frames / r["name"]).exists()]
if missing:
    raise SystemExit(f"{len(missing)} frames not in {args.frames}, e.g. {missing[:3]}")

# split by place: runs of consecutive frames per clip (names start with the clip, then the frame number)
split = {}
by_clip = {}
for r in sorted(use, key=lambda r: r["name"]):
    by_clip.setdefault(r["name"].split("_")[0], []).append(r["name"])
for clip, names in by_clip.items():
    if old:  # keep the earlier split; a new frame goes with its nearest earlier frame of the clip
        num = lambda n: int(n.split("_f")[1][:7])
        ref = [(num(n), sp) for n, sp in old.items() if n.split("_")[0] == clip]
        for n in names:
            split[n] = old.get(n) or min(ref, key=lambda t: abs(t[0] - num(n)))[1]
        continue
    runs = [names[i:i + args.block] for i in range(0, len(names), args.block)]
    nval = max(1, round(len(runs) * args.val)) if len(runs) > 2 else 0
    pick = set(rnd.sample(range(len(runs)), nval))
    for k, run in enumerate(runs):
        for n in run:
            split[n] = "val" if k in pick else "train"

counts = {"train": [0, 0], "val": [0, 0]}
for sp in ("train", "val"):
    for sub in ("images", "labels"):
        d = args.out / sub / sp
        d.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            f.unlink()  # our own links and label files from an earlier run of this script
for r in use:
    sp = split[r["name"]]
    src = args.frames / r["name"]
    dst = args.out / "images" / sp / r["name"]
    try:
        os.link(src, dst)
    except OSError:
        dst.write_bytes(src.read_bytes())
    W, H = r.get("width") or 1920, r.get("height") or 1080
    lines = []
    for p in r["polygons"]:
        pts = [(min(max(x / W, 0), 1), min(max(y / H, 0), 1)) for x, y in p["points"]]
        if len(pts) >= 3:
            lines.append(f"{cid[p['label']]} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in pts))
    (args.out / "labels" / sp / (Path(r["name"]).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    counts[sp][0] += 1; counts[sp][1] += len(lines)

(args.out / "data.yaml").write_text(
    f"path: {args.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
    f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)), encoding="utf-8")
print(f"classes {classes}; train {counts['train'][0]} images / {counts['train'][1]} polygons, "
      f"val {counts['val'][0]} images / {counts['val'][1]} polygons; {len(empty)} clean frames without a polygon, "
      f"{len(bg)} used as background")
print("wrote", args.out / "data.yaml")
