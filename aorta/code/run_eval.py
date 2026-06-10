import SimpleITK as sitk
import os, argparse, numpy as np, torch
from torch.utils.data import DataLoader
from Datasets.Cardiac2020 import Cardiac2020_base
from train_osc_attention import VNet_OSC_Attention
from utils.transform import Cardiac_transform
from utils.measures import dc, jc
from utils.utils import resize_sitk_compose

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    a = ap.parse_args()

    ns = argparse.Namespace(input_channel=1, output_channel=2, input_size=160, output_size=160,
                            structure='AO', class_n=2, rename_map=[0,96])

    ds = Cardiac2020_base(a.val_dir, ns, transform=Cardiac_transform, phase='valid')
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=1)

    model = VNet_OSC_Attention(n_channels=1, n_classes=2, normalization='batchnorm', has_dropout=False).cuda().eval()
    ckpt = torch.load(a.ckpt, map_location='cuda')
    sd = ckpt.get('state_dict', ckpt)
    
    # Strip the 'module.' prefix from the saved weights
    new_sd = {}
    for k, v in sd.items():
        new_sd[k.replace('module.', '')] = v
        
    # Load the weights strictly! If it passes this line, it worked.
    model.load_state_dict(new_sd, strict=True)

    dices, jaccs = [], []
    with torch.no_grad():
        for b in dl:
            x = b['image'].float().cuda()                 # (1,1,160,160,160)
            y = b['resize_label'].numpy().astype(np.uint8)  # compare on network grid
            y = y.squeeze()                                # (160,160,160)
            outputs = model(x)
            # If the model returns multiple heads, grab the first one (SDM)
            out_sdm = outputs[0] if isinstance(outputs, tuple) else outputs
            p = torch.sigmoid(-1500 * out_sdm).cpu().numpy()[0,0]
            pred = (p > 0.5).astype(np.uint8)
            dices.append(dc(pred, y)); jaccs.append(jc(pred, y))
            
            # --- NEW SAVE LOGIC ---
            # Create a folder to hold the visual predictions
            save_dir = "./test_predictions"
            os.makedirs(save_dir, exist_ok=True)
            
            # 1. Grab the metadata and resize the prediction
            nii_info = b['info']
            pred_resz = resize_sitk_compose(pred, nii_info)
            
            # Handle the extra dimension exactly like the training script
            if len(pred_resz.shape) == 4:
                pred_resz = pred_resz[:, :, :, 0]
            
            # 2. Convert the resized array to a NIfTI image and save it
            case_id = f"patient_{len(dices):02d}"
            save_path = os.path.join(save_dir, f"{case_id}_osc_pred.nii.gz")
            
            out_img = sitk.GetImageFromArray(pred_resz)
            sitk.WriteImage(out_img, save_path)
            # ----------------------

    print(f"Cases: {len(dices)} | Dice mean={np.mean(dices):.4f} ± {np.std(dices):.4f} | "
          f"Jaccard mean={np.mean(jaccs):.4f} ± {np.std(jaccs):.4f}")

if __name__ == "__main__":
    torch.cuda.set_device(0)
    main()
