import os, argparse, math
import torch
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np

from Datasets.Cardiac2020 import Cardiac2020_base
from utils.transform import Cardiac_transform
from utils.utils import save_chkpoint
from utils.losses.dice_loss import dice_loss

# --- import VNet (try a few common locations) ---
VNet = None
_try_paths = [
    ("Models.vnet.vnet", "VNet"),
    ("Models.vnet.vnet_base", "VNet"),
    ("vnet_base.vnet", "VNet"),
]
for mod, cls in _try_paths:
    try:
        m = __import__(mod, fromlist=[cls])
        VNet = getattr(m, cls)
        break
    except Exception:
        pass
if VNet is None:
    raise ImportError("Could not import baseline VNet. Tried: " + ", ".join(p[0] for p in _try_paths))

def train_one_epoch(loader, model, opt, args, epoch):
    model.train()
    losses = []
    for step, b in enumerate(loader):
        x = b['image'].float().cuda()            # (B,1,160,160,160)
        y = (b['label'].long().cuda() == 1)      # (B,160,160,160) foreground mask

        logits = model(x)                        # expect (B,1,160,160,160)
        probs  = torch.sigmoid(logits[:,0])      # (B,160,160,160)
        loss   = dice_loss(probs, y)

        opt.zero_grad()
        loss.backward()
        opt.step()

        losses.append(loss.item())
        if step % max(1, math.ceil(len(loader.dataset)/args.batch_size)) == 0:
            print(f"Epoch {epoch} Step {step}/{len(loader.dataset)} | DiceLoss={loss.item():.6f}")

    avg = float(np.mean(losses)) if losses else 0.0
    print(f"Epoch {epoch} average DiceLoss: {avg:.6f}")
    return avg

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_dir", required=True, help="fold*/trainset/image_ao_bbox")
    p.add_argument("--val_dir",   required=True, help="fold*/valset/image_ao_bbox")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--outdir", required=True)
    args = p.parse_args()

    torch.cuda.set_device(0)
    print("Using GPU 0")

    # dataset args matching our working setup
    ns = argparse.Namespace(input_channel=1, output_channel=2, input_size=160, output_size=160,
                            structure='AO', class_n=2, rename_map=[0,96])

    tr_ds = Cardiac2020_base(args.train_dir, ns, transform=Cardiac_transform, phase='train')
    vl_ds = Cardiac2020_base(args.val_dir,   ns, transform=Cardiac_transform, phase='valid')

    train_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=False, num_workers=1)
    # (optional) we don't need val loop for baseline training; evaluation is done with run_eval.py

    model = VNet(n_channels=1, n_classes=1, normalization='groupnorm', has_dropout=False).cuda()
    opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-8)
    sch = CosineAnnealingLR(opt, T_max=args.epochs)

    os.makedirs(os.path.join(args.outdir, "checkpoint"), exist_ok=True)

    for epoch in range(1, args.epochs+1):
        sch.step()
        _ = train_one_epoch(train_loader, model, opt, args, epoch)

        # save every 4 epochs (like paper)
        if epoch % 4 == 0:
            save_chkpoint(
                epoch,
                argparse.Namespace(
                    checkpoint_dir=os.path.join(args.outdir, "checkpoint"),
                    dir_name="vnet_base", batch_size=args.batch_size,
                    input_size=160, output_size=160, structure='AO'
                ),
                model, opt
            )

    # final checkpoint as well
    save_chkpoint(
        args.epochs,
        argparse.Namespace(
            checkpoint_dir=os.path.join(args.outdir, "checkpoint"),
            dir_name="vnet_base", batch_size=args.batch_size,
            input_size=160, output_size=160, structure='AO'
        ),
        model, opt
    )
    print("Training loop finished.")

if __name__ == "__main__":
    main()
