import os
import torch
import numpy as np
try:
    from skimage.morphology import skeletonize_3d
except Exception:
    def skeletonize_3d(x):
        return x
import nibabel as nib

from torch.utils.data import DataLoader, Dataset
import SimpleITK as sitk
from utils.utils import resize_image_itk, makeDirectionField
from glob import glob
import argparse
from utils.transform import Normalize_imgarr, Cardiac_transform


class Cardiac2020_base(Dataset):
    def __init__(self, root_dir, args, transform=None, phase=None):
        self.root_dir = root_dir  # 文件目录
        self.transform = transform
        self.structure = args.structure
        self.input_size = args.input_size
        self.output_size = args.output_size
        self.num_class = args.output_channel
        self.in_channel = args.input_channel
        self.phase = phase
        self.rename_map = args.rename_map

        if self.phase in ['train', 'valid', 'test']:
            self.images = self.find_data(self.root_dir)  # 目录里的所有文件
            self.labels = self.find_label(self.root_dir, structure=self.structure)
            assert len(self.images) == len(self.labels), 'Dataset Length ERROR!'
        else:
            print("Choosing type error, You have to choose the loading data type including: train, validation, test")

    def __len__(self):  # 返回整个数据集的大小
        return len(self.images)
    
    def find_data(self, dir_name):
        """Return a flat, sorted list of image file paths.
        Works when files are directly under dir_name (our folds) or nested in subfolders."""
        import os, glob
        files = sorted(glob.glob(os.path.join(dir_name, "*.nii")) +
                       glob.glob(os.path.join(dir_name, "*.nii.gz")))
        if files:  # flat layout (our case)
            return files

        # fallback: legacy layout with subfolders
        data_list = []
        dirs = sorted(os.listdir(dir_name))
        for d in dirs:
            image_path = os.path.join(dir_name, d)
            if os.path.isdir(image_path):
                data = sorted(glob.glob(os.path.join(image_path, "*.nii")) +
                              glob.glob(os.path.join(image_path, "*.nii.gz")))
                data_list.extend(data)
        return data_list


    def find_label(self, dir_name, structure):
        lable_dir_name = str(dir_name).replace('image_ao_bbox', 'label_ao_bbox')
        # lable_dir_name = lable_dir_name + "/" + str(structure)
        data_list = self.find_data(lable_dir_name)
        return data_list



    def __getitem__(self, index):
        # Paired paths prepared in __init__
        img_path = self.images[index]
        lab_path = self.labels[index]

        input_dimen  = (self.input_size,  self.input_size,  self.input_size)
        output_dimen = (self.output_size, self.output_size, self.output_size)

        # Read volumes
        itkimage = sitk.ReadImage(img_path)
        itklabel = sitk.ReadImage(lab_path)

        # Case name
        name = os.path.basename(img_path)
        if name.endswith(".nii.gz"):
            name = name[:-7]
        elif name.endswith(".nii"):
            name = name[:-4]

        if self.phase == "train":
            # Resample
            itkimgResampled = resize_image_itk(itkimage, input_dimen, resamplemethod=sitk.sitkLinear)
            itklabResampled = resize_image_itk(itklabel, output_dimen, resamplemethod=sitk.sitkNearestNeighbor)

            img_data = sitk.GetArrayFromImage(itkimgResampled).astype("float32")
            img_data = Normalize_imgarr(img_data)
            lab_data = sitk.GetArrayFromImage(itklabResampled).astype("int32")

            # Remap labels (AO 96 -> class 1)
            lab_r_data = np.zeros(lab_data.shape, dtype="int32")
            for i, v in enumerate(self.rename_map):
                lab_r_data[lab_data == v] = i

            # Optional transform
            if self.transform is not None:
                sample_temp = {"image": img_data, "label": lab_r_data}
                img_data, lab_r_data = self.transform(sample_temp, self.phase)

            # Pack to C,D,H,W
            batch_img = np.zeros((self.in_channel, *input_dimen), dtype="float32")
            batch_img[self.in_channel - 1] = img_data

            return {
                "image": batch_img,
                "label": lab_r_data,
            }

        elif self.phase in ("valid", "test"):
            itkimgResampled = resize_image_itk(itkimage, input_dimen, resamplemethod=sitk.sitkLinear)
            itklabResampled = resize_image_itk(itklabel, output_dimen, resamplemethod=sitk.sitkNearestNeighbor)

            img_data = sitk.GetArrayFromImage(itkimgResampled).astype("float32")
            img_data = Normalize_imgarr(img_data)
            resize_lab_data = sitk.GetArrayFromImage(itklabResampled).astype("int32")
            lab_data        = sitk.GetArrayFromImage(itklabel).astype("int32")

            lab_r_data = np.zeros(lab_data.shape, dtype="int32")
            resize_lab_r_data = np.zeros(resize_lab_data.shape, dtype="int32")
            for i, v in enumerate(self.rename_map):
                lab_r_data[lab_data == v] = i
                resize_lab_r_data[resize_lab_data == v] = i

            batch_img = np.zeros((self.in_channel, *input_dimen), dtype="float32")
            batch_img[self.in_channel - 1] = img_data

            import nibabel as nib
            vol_file = nib.load(img_path)
            info = {
                "orig_size":      itkimage.GetSize(),
                "orig_spacing":   itkimage.GetSpacing(),
                "orig_direction": itkimage.GetDirection(),
                "origin":         itkimage.GetOrigin(),
                "ref_affine":     vol_file.affine,
                "name":           name,
            }

            return {
                "image":        batch_img,
                "label":        lab_r_data,
                "resize_label": resize_lab_r_data,
                "info":         info,
            }
        else:
            raise ValueError(f"Unknown phase: {self.phase}")
BATCH_SIZE = 1
Renam_map = [0, 32, 64, 96, 128, 160, 192, 224, 255]
STRUCTRUE = ['bg', 'LA', 'SVC', 'AO', 'RA', 'RV', 'LV', 'EE', 'PA']

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='3D-UNet Cardiac Dataset -- Train',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--phase', type=str, default='train', help='mode:train/test/gen_map')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--input_size', type=int, default=192, help='input network volume size')
    parser.add_argument('--input_channel', type=int, default=1, help='input network volume channel')
    parser.add_argument('--output_size', type=int, default=192, help='output network volume size')
    parser.add_argument('--output_channel', type=int, default=2, help='output network volume channel')
    parser.add_argument('--image_dir', type=str,
                        default='D:\\ct_tmp\\image_ao_bbox',
                        help='directory of image data')
    parser.add_argument('--structure', type=str, default='AO', help='structure:EE/LA/SVC/AO/RA/RV/LV/PA')
    parser.add_argument('--testdata_directory', type=str,
                        default='D:\\ct_tmp\\dtest_data',
                        help='directory of testdata')
    parser.add_argument('--checkpoint_dir', type=str, default='../outcome/model/checkpoint',
                        help='directory of checkpoint')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--beta1', type=float, default=0.5, help='momentum term of Adam')
    parser.add_argument('--epochs', type=int, default=40000, help='number of epochs')
    parser.add_argument('--save_intval', type=int, default=1, help='model save interval')

    args = parser.parse_args()

    rename_map = [0]
    rename_map.append(Renam_map[STRUCTRUE.index(args.structure)])
    args.rename_map = rename_map

    train_dataset = Cardiac2020_base(root_dir=args.image_dir, args=args, transform=Brain_transform, phase='train')
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
    for i_batch, batch_data in enumerate(train_dataloader):
        print(i_batch)  # 打印batch编号
        print(batch_data['image'].size())  # 打印该batch里面图片的大小
        print(batch_data['label'].size())  # 打印该batch里面图片的标签
        print("=========")

try:
    from skimage.morphology import skeletonize_3d
except Exception:
    def skeletonize_3d(x):
        return x

except Exception:
    def skeletonize_3d(x):
        return x
  # original
except Exception:
    def skeletonize_3d(x):
        return x  # fallback: passthrough if unavailable

