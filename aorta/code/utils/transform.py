import random
import numpy as np
import copy
from scipy.ndimage import rotate,shift
from skimage.exposure import rescale_intensity
import torchvision.transforms as ts

class DataAugmentation:
    def __init__(self):
        pass

    def RandomCrop3D(self,itkimg_data,itklabel_data,cropSize,p=0.9):
        if random.uniform(0, 1) < p:
            src_img = itkimg_data.copy()
            src_label = itklabel_data.copy()

            # randomly select a box anchor
            l, w, h = src_img.shape
            l_rand = np.arange(l - cropSize)  # 随机选择一个值作为起点,这里是生成了一个起点序列
            w_rand = np.arange(w - cropSize)
            h_rand = np.arange(h - cropSize)
            np.random.shuffle(l_rand)  # 对起点序列进行随机打乱
            np.random.shuffle(w_rand)
            np.random.shuffle(h_rand)
            pos = np.array([l_rand[0], w_rand[0], h_rand[0]])  # 获得起点坐标
            # crop 从而产生一个对应的图像数据
            itkimg_data = copy.deepcopy(
                src_img[pos[0]:pos[0] + cropSize,pos[1]:pos[1] + cropSize, pos[2]:pos[2] + cropSize])
            itklabel_data = copy.deepcopy(
                src_label[pos[0]:pos[0] + cropSize,pos[1]:pos[1] + cropSize, pos[2]:pos[2] + cropSize])
        return itkimg_data,itklabel_data

    def RandomRotate3D(self,itkimg_data,itklabel_data,p=0.65):
        """
        :param itkimg_data: array
        :param itklabel_data: array
        :param p: float
        :return:
        """
        if np.random.random() > p:
            rand_angle = [-25, 25]
            np.random.shuffle(rand_angle)
            itkimg_data = rotate(itkimg_data, angle=rand_angle[0], axes=(1, 0), reshape=False, order=1)
            itklabel_data = rotate(itklabel_data, angle=rand_angle[0], axes=(1, 0), reshape=False, order=0)
        return itkimg_data,itklabel_data

def Normalize_imgarr_detection(img_arr):
    p5 = np.percentile(img_arr, 0.5)
    p95 = np.percentile(img_arr, 99)
    # img_arr = rescale_intensity(img_arr, in_range=(p5, p95))
    img_arr[img_arr > p95] = p95
    img_arr[img_arr < p5] = p5
    m = np.mean(img_arr, axis=(0, 1, 2))
    # s = np.std(img_arr, axis=(0, 1, 2))
    img_arr = (np.array(img_arr) - np.min(img_arr)) / (np.max(img_arr) - np.min(img_arr))
    img_arr = img_arr * 2.0 - 1.0 #保证其归一化到[-1,1]
    # print('min = ',np.min(img_arr),'max = ',np.max(img_arr))
    return img_arr

def Normalize_imgarr(img_arr):
    p5 = np.percentile(img_arr, 0.5)
    p95 = np.percentile(img_arr, 99)
    # img_arr = rescale_intensity(img_arr, in_range=(p5, p95))
    img_arr[img_arr > p95] = p95
    img_arr[img_arr < p5] = p5
    m = np.mean(img_arr, axis=(0, 1, 2))
    s = np.std(img_arr, axis=(0, 1, 2))
    img_arr = (img_arr - m) / s
    return img_arr

def Cardiac_transform(sample,phase):
    image = sample['image']
    label = sample['label']

    if phase == 'train':
        if np.random.random() > 0.65:
            # 旋转
            rand_angle = [-25, 25]       #只有两个角度
            np.random.shuffle(rand_angle)
            # rand_angle_arr = np.arange(51)
            # np.random.shuffle(rand_angle_arr)
            # rand_angle = rand_angle_arr - 25
            image = rotate(image, angle=rand_angle[0], axes=(1, 0), reshape=False, order=1)
            label = rotate(label, angle=rand_angle[0], axes=(1, 0), reshape=False, order=0)
        image = Normalize_imgarr(image)  # 归一化
    else:
        image = Normalize_imgarr(image)

    return image,label
