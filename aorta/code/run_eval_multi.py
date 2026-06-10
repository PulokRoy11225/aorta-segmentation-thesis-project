import argparse, torch, numpy as np
from torch.utils.data import DataLoader
from Datasets.Cardiac2020 import Cardiac2020_base
from utils.transform import Cardiac_transform
from utils.measures import dc, jc
from Models.vnet.vnet_MultiHead import VNetMultiHead

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val_dir', required=True)
    ap.add_argument('--ckpt', required=True)
    args = ap.parse_args()

    ds = Cardiac2020_base(args.val_dir, argparse.Namespace(
        structure='AO', input_size=160, output_size=160,
        input_channel=1, output_channel=2, rename_map=[0,96]
    ), transform=Cardiac_transform, phase='valid')
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=1)

    model = VNetMultiHead(n_channels=1, n_classes=2,
                          normalization='groupnorm', has_dropout=False).cuda().eval()
    ckpt = torch.load(args.ckpt, map_location='cuda')
    sd = ckpt.get('state_dict', ckpt)
    model.load_state_dict(sd, strict=False)

    dices, jaccs = [], []
    with torch.no_grad():
        for b in dl:
            x = b['image'].float().cuda()               # (1,1,160,160,160)
            y = b['resize_label'].numpy().astype(np.uint8)  # (160,160,160)
            _, out_dis = model(x)                        # <— use distance head
            p = torch.sigmoid(-1500 * out_dis).cpu().numpy()[0,0]  # (160,160,160)
            pred = (p > 0.5).astype(np.uint8)
            dices.append(dc(pred, y))
            jaccs.append(jc(pred, y))

    print(f"Cases: {len(dices)} | Dice mean={np.mean(dices):.4f} ± {np.std(dices):.4f} | "
          f"Jaccard mean={np.mean(jaccs):.4f} ± {np.std(jaccs):.4f}")

if __name__ == "__main__":
    torch.cuda.set_device(0)
    main()
