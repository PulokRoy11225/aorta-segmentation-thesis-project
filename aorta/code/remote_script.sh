#!/bin/bash
set -euo pipefail

# Initialize conda
source ~/miniconda/etc/profile.d/conda.sh
conda activate aorta

cd ~/proj/aorta/code

# A) Patch scheduler gamma
cp -n train.py train.py.bak_step3
perl -0777 -pe 's/StepLR\s*\(\s*optimizer\s*,\s*step_size\s*=\s*([0-9]+)\s*,\s*gamma\s*=\s*0\.1\s*\)/StepLR(optimizer, step_size=\1, gamma=0.5)/g' -i train.py

# B) Train
RUN=WD1e6_LR1e3_SchG05_$(date +%Y%m%d_%H%M%S)
mkdir -p ./saved_models/${RUN}/{checkpoint,outcome}

python train.py --phase train --start_epoch 0 \
  --image_dir /home/zhanbei/seg_osc/dataset_osc_pro/train/image_ao_bbox \
  --testdata_directory /home/zhanbei/seg_osc/dataset_osc_pro/osc_test_data/image_ao_bbox \
  --structure AO \
  --checkpoint_dir ./saved_models/${RUN}/checkpoint \
  --output_dir ./saved_models/${RUN}/outcome \
  --epochs 80 --batch_size 1 --input_size 160 --output_size 160 \
  --lr_rate 0.001 --weight_decay 1e-6 --save_intval 4 \
  | tee ./saved_models/${RUN}/train_log.txt

# C) Test + save log
mkdir -p ./saved_models/${RUN}/out_test
CKPT=$(find ./saved_models/${RUN}/checkpoint -type f -name 'epoch_*.pth.tar' | sort -V | tail -n 1)
echo "Using checkpoint: $CKPT"
python train.py --phase test --structure AO --start_epoch 0 \
  --resume "$CKPT" \
  --output_dir "./saved_models/${RUN}/out_test" \
  | tee "./saved_models/${RUN}/out_test/test_log.txt"

# D) Compute metrics
python - << 'PY'
import re, numpy as np, sys, glob, os
runs = sorted(glob.glob('./saved_models/WD1e6_LR1e3_SchG05_*'))
run  = os.path.basename(runs[-1])
p    = f'./saved_models/{run}/out_test/test_log.txt'
txt  = open(p, 'r', encoding='utf-8').read()

dice = [float(x) for x in re.findall(r'Dice\s*=\s*([0-9.]+)', txt)]
jac  = [float(x) for x in re.findall(r'Jaccard\s*=\s*([0-9.]+)', txt)]
hd   = [float(x) for x in re.findall(r'HD(?:95)?\s*=\s*([0-9.]+)', txt)]

def m(a): return round(float(np.mean(a)),4) if a else float('nan')
print("RUN:", run)
print("Cases:", len(dice))
print("Mean Dice:", m(dice))
print("Mean Jaccard:", m(jac))
print("Mean HD/HD95:", m(hd))
PY
