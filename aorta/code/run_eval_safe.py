import os, argparse, numpy as np, torch
import nibabel as nib

# --- monkey-patch nib.load: return identity affine if file is malformed (.nii.gz not gzipped) ---
def _safe_nib_load(path):
    try:
        return nib.load(path)
    except Exception:
        class _Dummy:  # minimal object with an affine
            affine = np.eye(4)
        return _Dummy()
nib.load = _safe_nib_load

from torch.utils.data import DataLoader
from Datasets.Cardiac2020 import Cardiac2020_base
from Models.vnet.vnet_sdm import VNet_sdm
from utils.transform import Cardiac_transform
from utils.measures import dc, jc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    a = ap.parse_args()

    ns = argparse.Namespace(input_channel=1, output_channel=2, input_size=160, output_size=160,
                            structure='AO', class_n=2, rename_map=[0,96])

    ds = Cardiac2020_base(a.val_dir, ns, transform=Cardiac_transform, phase='valid')
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=1)

    model = VNet_sdm(n_channels=1, n_classes=1, normalization='groupnorm', has_dropout=False).cuda().eval()
    ckpt = torch.load(a.ckpt, map_location='cuda')
    sd = ckpt.get('state_dict', ckpt)
    model.load_state_dict(sd, strict=False)

    dices, jaccs = [], []
    with torch.no_grad():
        for b in dl:
            x = b['image'].float().cuda()
            y = b['resize_label'].numpy().astype(np.uint8).squeeze()
            p = torch.sigmoid(-1500 * model(x)).cpu().numpy()[0,0]
            pred = (p > 0.5).astype(np.uint8)
            dices.append(dc(pred, y)); jaccs.append(jc(pred, y))

    print(f"Cases: {len(dices)} | Dice mean={np.mean(dices):.4f} ± {np.std(dices):.4f} | "
          f"Jaccard mean={np.mean(jaccs):.4f} ± {np.std(jaccs):.4f}")

if __name__ == "__main__":
    torch.cuda.set_device(0)
    main()
