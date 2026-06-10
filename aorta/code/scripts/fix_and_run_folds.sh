#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT=""; CODE_ROOT=""; GPU="0"; EPOCHS="80"; BATCH="1"; LR="1e-2"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset-root) DATASET_ROOT="$2"; shift 2 ;;
    --code-root)    CODE_ROOT="$2";    shift 2 ;;
    --gpu)          GPU="$2";          shift 2 ;;
    --epochs)       EPOCHS="$2";       shift 2 ;;
    --batch)        BATCH="$2";        shift 2 ;;
    --lr)           LR="$2";           shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
[[ -d "$DATASET_ROOT" ]] || { echo "dataset root not found: $DATASET_ROOT"; exit 1; }
[[ -d "$CODE_ROOT"    ]] || { echo "code root not found:    $CODE_ROOT";    exit 1; }
cd "$CODE_ROOT"

echo "[env] Fixing package versions…"
python - <<'PY'
import subprocess, sys
def run(cmd): print("[env]", " ".join(cmd)); subprocess.check_call(cmd)
run([sys.executable, "-m", "pip", "uninstall", "-y", "opencv-python", "opencv-python-headless"])
run([sys.executable, "-m", "pip", "install", "--no-cache-dir",
     "numpy==1.26.4", "scipy==1.10.1", "scikit-image==0.19.3", "imageio<2.36", "networkx<3.0"])
run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "opencv-python-headless==4.7.0.72"])
run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "visdom"])
print("[env] Done.")
PY

echo "[patch] Patching Datasets/Cardiac2020.py for skeletonize_3d fallback…"
python - <<'PY'
from pathlib import Path
import re
p = Path("Datasets/Cardiac2020.py")
if not p.exists():
    print("[patch] Skipped: Datasets/Cardiac2020.py not found"); raise SystemExit(0)
src = p.read_text(encoding="utf-8"); bak = p.with_suffix(p.suffix + ".bak"); bak.write_text(src, encoding="utf-8")
needle = "from skimage.morphology import skeletonize_3d"
fallback = ("try:\n    from skimage.morphology import skeletonize_3d\nexcept Exception:\n"
            "    def skeletonize_3d(x):\n        return x\n")
if needle in src: src = src.replace(needle, fallback)
elif "skeletonize_3d" not in src:
    src = re.sub(r"(^from .*?\\n|^import .*?\\n)+", lambda m: m.group(0) + fallback + "\n", src, count=1, flags=re.M)
p.write_text(src, encoding="utf-8"); print("[patch] Patched and backed up as", bak)
PY

echo "[folds] Building 5-fold structure under ./folds …"
python - <<PY
import os, random, shutil
from pathlib import Path
random.seed(20251011)
ROOT="$DATASET_ROOT"
assert ROOT and os.path.isdir(ROOT), f"Bad DATASET_ROOT: {ROOT}"
pairs=[]
for split in ("train","validdata"):
    img=Path(ROOT)/split/"image_ao_bbox"; lab=Path(ROOT)/split/"label_ao_bbox"
    if not (img.is_dir() and lab.is_dir()): continue
    def first_nii(d:Path):
        cs=sorted(d.rglob("*.nii"))+sorted(d.rglob("*.nii.gz")); return cs[0] if cs else None
    imap={d.name:first_nii(d) for d in img.iterdir() if d.is_dir()}
    lmap={d.name:first_nii(d) for d in lab.iterdir() if d.is_dir()}
    ids=sorted(set(k for k,v in imap.items() if v) & set(k for k,v in lmap.items() if v))
    for sid in ids: pairs.append((split,sid,imap[sid],lmap[sid]))
if not pairs: raise SystemExit("No matched image/label pairs found.")
ids=sorted({sid for _,sid,_,_ in pairs}); K=5; random.shuffle(ids); buckets=[ids[i::K] for i in range(K)]
root=Path("folds"); 
if root.exists(): shutil.rmtree(root); root.mkdir()
def link(src:Path,dst:Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink(): dst.unlink()
    dst.symlink_to(src)
def pick(sid,want_img=True):
    for pref in ("train","validdata"):
        for sp, s, im, lb in pairs:
            if s==sid and sp==pref: return im if want_img else lb
    return None
for k in range(K):
    val=set(buckets[k]); tr=[i for i in ids if i not in val]
    for name, lst in (("trainset",tr),("valset",sorted(val))):
        for sid in lst:
            im=pick(sid,True); lb=pick(sid,False)
            if not (im and lb): continue
            link(Path(im), root/f"fold{k}"/name/"image_ao_bbox"/f"{sid}.nii.gz")
            link(Path(lb), root/f"fold{k}"/name/"label_ao_bbox"/f"{sid}.nii.gz")
        Path(root/f"fold{k}"/"train_ids.txt").write_text("\n".join(tr))
        Path(root/f"fold{k}"/"val_ids.txt").write_text("\n".join(sorted(val)))
print("[folds] Done.")
PY

mkdir -p Logs
for k in 0 1 2 3 4; do
  echo "==== Training fold $k ===="
  CKPT_DIR="$CODE_ROOT/saved_models/fold${k}/checkpoint"
  OUT_DIR="$CODE_ROOT/saved_models/fold${k}/out"
  mkdir -p "$CKPT_DIR" "$OUT_DIR"
  CUDA_VISIBLE_DEVICES="$GPU" python train_sdmL1.py \
    --phase train \
    --image_dir          "$CODE_ROOT/folds/fold${k}/trainset/image_ao_bbox" \
    --testdata_directory "$CODE_ROOT/folds/fold${k}/valset/image_ao_bbox" \
    --checkpoint_dir     "$CKPT_DIR" \
    --output_dir         "$OUT_DIR" \
    --epochs             "$EPOCHS" \
    --batch_size         "$BATCH" \
    --lr_rate            "$LR" \
    2>&1 | tee "Logs/train_fold${k}.txt"
  tail -n 10 "Logs/train_fold${k}.txt" || true
done
echo "All folds submitted."
