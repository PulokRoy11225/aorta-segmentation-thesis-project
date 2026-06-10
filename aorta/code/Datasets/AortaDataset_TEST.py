

import os
import torch
import numpy as np
from skimage.morphology import skeletonize_3d
import nibabel as nib

from torch.utils.data import DataLoader,Dataset
import SimpleITK as sitk
from utils.utils import resize_image_itk
from glob import glob
import argparse
from utils.transform import Normalize_imgarr,Cardiac_transform
from Datasets.evaluation.cross_validation import split_folds

class AortaDataset_TEST(Dataset):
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
            # self.images = self.find_data(self.root_dir)  # 目录里的所有文件
            # self.labels = self.find_label(self.root_dir, structure=self.structure)
            # assert len(self.images) == len(self.labels), 'Dataset Length ERROR!'
            self.images = self.find_data(self.root_dir)  # 读取相应目录下的文件
            self.labels = self.find_label(self.root_dir, structure=self.structure)
            assert len(self.images) == len(self.labels), 'Dataset Length ERROR!'
        else:
            print("Choosing type error, You have to choose the loading data type including: train, validation, test")

    def __len__(self):  # 返回整个数据集的大小
        return len(self.images)

    def __getitem__(self, index):
        # 根据索引index返回dataset[index],是对单张图片进行处理
        batch_img = np.zeros([self.in_channel, self.input_size, self.input_size, self.input_size]).astype('float32')
        batch_label = np.zeros([self.in_channel, self.input_size, self.input_size, self.input_size]).astype('float32')

        input_dimen = (self.input_size, self.input_size, self.input_size)
        output_dimen = (self.output_size, self.output_size, self.output_size)
        img_path = str(self.images[index])[2:-2]  # 由于列表元素取出来首位包含[]这个框，要去掉！
        lab_path = str(self.labels[index])[2:-2]
        itkimage = sitk.ReadImage(img_path)
        itklabel = sitk.ReadImage(lab_path)
        # print('图像shape',sitk.GetArrayFromImage(itklabel).shape)

        name = str(str(img_path).split("/", -1)[-1])[:-12]

        if self.phase == "train":
            itkimgResampled = resize_image_itk(itkimage, input_dimen, resamplemethod=sitk.sitkLinear)
            itklabResampled = resize_image_itk(itklabel, output_dimen, resamplemethod=sitk.sitkNearestNeighbor)

            img_data = sitk.GetArrayFromImage(itkimgResampled)
            lab_data = sitk.GetArrayFromImage(itklabResampled)

            # rename labels
            lab_data = lab_data.astype('int32')
            lab_r_data = np.zeros(lab_data.shape, dtype='int32')
            for i in range(len(self.rename_map)):
                lab_r_data[lab_data == self.rename_map[i]] = i

            sample_temp = {
                "image": img_data,
                "label": lab_r_data
            }
            if self.transform is not None:
                img_data, lab_r_data = self.transform(sample_temp, self.phase)

            # Totensor，C,D,H,W 加上通这个维度
            batch_img[self.in_channel - 1, :, :, :] = img_data
            batch_label[self.in_channel - 1, :, :, :] = lab_r_data

            # 这里要把label变为one_hot标签
            # ont_hot_label = torch.nn.functional.one_hot(torch.from_numpy(lab_r_data).long(), 2)
            # ont_hot_label = ont_hot_label.permute((3, 0, 1, 2))  # 标签已检查，在切片上能对应上

            sample = {
                "image": batch_img,
                # "label": batch_label,
                "label": lab_r_data,
            }

        elif self.phase == "valid" or self.phase == "test":
            # 与train的区别在于label不resize，作为ground truth
            itkimgResampled = resize_image_itk(itkimage, input_dimen, resamplemethod=sitk.sitkLinear)
            itklabResampled = resize_image_itk(itklabel, output_dimen, resamplemethod=sitk.sitkNearestNeighbor)
            img_data = sitk.GetArrayFromImage(itkimgResampled)
            resize_lab_data = sitk.GetArrayFromImage(itklabResampled)
            lab_data = sitk.GetArrayFromImage(itklabel)

            img_data = Normalize_imgarr(img_data)  # 归一化
            vol_file = nib.load(img_path)
            ref_affine = vol_file.affine

            # rename labels
            lab_r_data = np.zeros(lab_data.shape, dtype='int32')
            resize_lab_r_data = np.zeros(resize_lab_data.shape, dtype='int32')
            for i in range(len(self.rename_map)):
                lab_r_data[lab_data == self.rename_map[i]] = i
                resize_lab_r_data[resize_lab_r_data == self.rename_map[i]] = i

            # 自动完成转换 W,H,D --> D,H,W
            # Totensor，C,D,H,W
            batch_img[self.in_channel - 1, :, :, :] = img_data
            batch_label[self.in_channel - 1, :, :, :] = resize_lab_r_data

            # print('lab_r_data 标签数量统计', np.bincount(lab_r_data.flatten()))

            info = {
                "orig_size": itkimage.GetSize(),
                "orig_spacing": itkimage.GetSpacing(),
                "orig_direction": itkimage.GetDirection(),
                "origin": itkimage.GetOrigin(),
                "ref_affine": ref_affine,
                "name": name
            }

            sample = {
                "image": batch_img,
                # "label": batch_label,
                "label": lab_r_data,
                "resize_label": resize_lab_r_data,
                "info": info,
            }

        return sample  # 返回该样本


    def find_data(self, dir_name):
        data_list = []
        dirs = os.listdir(dir_name)
        dirs.sort()
        for dir in dirs:
            image_path = os.path.join(dir_name, dir)
            data = glob('{}/*.nii.gz'.format(image_path))
            if data:
                data_list.append(data)
        return data_list

    def find_label(self, dir_name, structure):
        lable_dir_name = str(dir_name).replace('image_ao_bbox', 'label_ao_bbox')
        # lable_dir_name = lable_dir_name + "/" + str(structure)
        data_list = self.find_data(lable_dir_name)
        return data_list


BATCH_SIZE = 1
Renam_map = [0,32,64,96,128,160,192,224,255]
STRUCTRUE = ['bg','LA','SVC','AO','RA','RV','LV','EE','PA']

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='3D-UNet Cardiac Dataset -- Train',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--phase', type=str, default='train', help='mode:train/test/gen_map')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--input_size', type=int, default=160, help='input network volume size')
    parser.add_argument('--input_channel', type=int, default=1, help='input network volume channel')
    parser.add_argument('--output_size', type=int, default=160, help='output network volume size')
    parser.add_argument('--output_channel', type=int, default=2, help='output network volume channel')
    parser.add_argument('--image_dir', type=str,
                        default='/home/amax/xiangxi-ubuntu/xiangxi/heart/bbox/ao_bbox/image_ao_bbox',
                        help='directory of image data')
    parser.add_argument('--structure', type=str, default='AO', help='structure:EE/LA/SVC/AO/RA/RV/LV/PA')
    parser.add_argument('--testdata_directory', type=str,
                        default='/home/amax/xiangxi-ubuntu/xiangxi/heart/testdata/bbox/ao_bbox/image_ao_bbox',
                        help='directory of testdata')
    parser.add_argument('--checkpoint_dir', type=str, default='./saved_models/Cardiac2020/checkpoint',
                        help='directory of checkpoint')
    parser.add_argument('--lr_rate', type=float, default=0.01, help='learning rate')
    parser.add_argument('--weight_decay', default=1e-8, type=float, help='weights regularizer')
    parser.add_argument('--beta1', type=float, default=0.5, help='momentum term of Adam')
    parser.add_argument('--epochs', type=int, default=6000, help='number of epochs')
    parser.add_argument('--save_intval', type=int, default=10, help='model save interval')
    parser.add_argument('--start_epoch', type=int, default=80, help='start epoch')
    parser.add_argument('--resume', type=str, default=None, help='model path')
    parser.add_argument('--output_dir', type=str, default='./saved_models/outcome/', help='saved model path')
    parser.add_argument('--dir_name', type=str, default='vnet_base_crossvalidation', help='saved model name')

    args = parser.parse_args()

    Rename_map = [0, 32, 64, 96, 128, 160, 192, 224, 255]
    STRUCTRUE = ['bg', 'LA', 'SVC', 'AO', 'RA', 'RV', 'LV', 'EE', 'PA']
    args.rename_map = [0]
    args.rename_map.append(Rename_map[STRUCTRUE.index(args.structure)])

    save_dir = os.path.join(args.checkpoint_dir, args.dir_name, 'checkpoint_' + args.structure)
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)

    args.checkpoint_dir = os.path.join(args.checkpoint_dir, args.dir_name)
    args.output_dir = os.path.join(args.output_dir, args.dir_name)

    if args.start_epoch > 0:
        args.resume = os.path.join(save_dir, "%s_%s_%s" % (BATCH_SIZE, args.input_size, args.output_size),
                                   "epoch_%s.pth.tar" % (args.start_epoch))

    # 已完成 4-fold 数据集的分割，并存储于.json文件夹中
    # main(args)



