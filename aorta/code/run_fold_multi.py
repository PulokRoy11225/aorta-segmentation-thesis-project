import os, argparse, math
import torch, torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from Datasets.Cardiac2020 import Cardiac2020_base
from Models.vnet.vnet_MultiHead import VNetMultiHead as VNet_sdm
from utils.losses.dice_loss import dice_loss
from utils.utils import compute_sdf, save_chkpoint

def train_one_epoch(loader, model, opt, args, epoch):
    model.train()
    losses = []
    for step, batch in enumerate(loader):
        x = batch['image'].float().cuda()
        y = batch['label'].long().cuda()

        out_tmp = model(x)
        out_logits, out_dis = (out_tmp if isinstance(out_tmp, tuple) else (None, out_tmp))

        with torch.no_grad():
            gt_dis = compute_sdf(y.cpu().numpy(), out_dis.shape)
            gt_dis = torch.from_numpy(gt_dis).float().cuda()
            gt_dis_prob = 1.0 / (1.0 + torch.exp(1500 * gt_dis))
            _ = dice_loss(gt_dis_prob[:,0], y==1)  # sanity check

        loss_l1   = torch.norm(out_dis - gt_dis, 1) / torch.numel(out_dis)
        outputs_p = torch.sigmoid(-1500 * out_dis)
        loss_dice = dice_loss(outputs_p[:,0], y==1)
        loss = 0.5*(loss_l1 + loss_dice)

        opt.zero_grad(); loss.backward(); opt.step()

        losses.append(loss.item())
        if step % max(1, math.ceil(len(loader.dataset)/args.batch_size)) == 0:
            print(f"Epoch {epoch} Step {step}/{len(loader)} | loss={loss.item():.6f} L1={loss_l1.item():.6f} Dice={loss_dice.item():.6f}")
    avg = sum(losses)/len(losses) if losses else 0.0
    print(f"Epoch {epoch} average loss: {avg:.6f}")
    return avg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_dir', required=True)
    ap.add_argument('--val_dir',   required=True)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch_size', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1e-2)
    ap.add_argument('--weight_decay', type=float, default=1e-8)
    ap.add_argument('--outdir', default='saved_models/A_fold0')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.join(args.outdir,'checkpoint'), exist_ok=True)

    # args expected by Cardiac2020_base
    ns = argparse.Namespace(
        input_channel=1,
        output_channel=2,
        input_size=160,
        output_size=160,   # <-- missing before
        structure='AO',
        class_n=2,
        rename_map=[0,96]
    )

    train_ds = Cardiac2020_base(root_dir=args.train_dir, args=ns, transform=None, phase='train')
    val_ds   = Cardiac2020_base(root_dir=args.val_dir,   args=ns, transform=None, phase='valid')
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=1)
    val_loader   = DataLoader(val_ds,   batch_size=1,               shuffle=False, num_workers=1)

    model = VNet_sdm(n_channels=1, n_classes=ns.output_channel-1, normalization='groupnorm', has_dropout=False).cuda()
    opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    sch = CosineAnnealingLR(opt, T_max=args.epochs)

    for epoch in range(1, args.epochs+1):
        _ = train_one_epoch(train_loader, model, opt, args, epoch)
        sch.step()
        if epoch % 4 == 0:
            save_chkpoint(epoch, argparse.Namespace(checkpoint_dir=os.path.join(args.outdir,'checkpoint'), dir_name='vnet_base', batch_size=args.batch_size, input_size=ns.input_size, output_size=ns.output_size, structure=ns.structure), model, opt)
    print("Training loop finished.")

if __name__ == '__main__':
    print("Using GPU 0"); torch.cuda.set_device(0)
    main()
