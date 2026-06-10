import numpy as np
import SimpleITK as sitk
import os
import torch
import nibabel as nib
from skimage.transform import resize
from PIL import Image
import copy
from scipy.ndimage import measurements

from scipy.ndimage import distance_transform_edt as distance
from skimage import segmentation as skimage_seg
from skimage.morphology import skeletonize_3d

def makeDirectionField(skeletonize):
    """
    get every point's next direction
    :param skeletonize: volume data's skeleton
    :return: direction field map
    steps: up, down, front, backward, left, right
    """
    d, h, w = skeletonize.shape[:]
    print(skeletonize.shape)
    direct_field = np.zeros((7, d, h, w), dtype=int)
    steps = [[0, 0, 1], [0, 0, -1],
             [0, 1, 0], [0, -1, 0],
             [1, 0, 0], [-1, 0, 0]]

    indexs = np.argwhere(skeletonize == 1)
    print(len(indexs))
    for idx in indexs:
        for ind, step in enumerate(steps):
            i_step = idx[0] + step[0]
            j_step = idx[1] + step[1]
            k_step = idx[2] + step[2]

            if 0 <= i_step < d and 0 <= j_step < h and 0 <= k_step < w:
                if skeletonize[i_step, j_step, k_step] == 1:
                    direct_field[ind + 1, idx[0], idx[1], idx[2]] = 1
            else:
                if skeletonize[i_step, j_step, k_step] == 1:
                    direct_field[ind, idx[0], idx[1], idx[2]] = 1
    return direct_field

def resize_image_itk(itkimage, newSize, resamplemethod):
    resampler = sitk.ResampleImageFilter()
    originSize = itkimage.GetSize()  # 原来的体素块尺寸
    originSpacing = itkimage.GetSpacing()
    newSize = np.array(newSize,float)
    factor = originSize / newSize
    newSpacing = originSpacing * factor
    newSize = newSize.astype(int) #spacing肯定不能是整数
    resampler.SetReferenceImage(itkimage)  # 需要重新采样的目标图像
    resampler.SetSize(newSize.tolist())
    resampler.SetOutputSpacing(newSpacing.tolist())
    resampler.SetTransform(sitk.Transform(3, sitk.sitkIdentity))
    resampler.SetInterpolator(resamplemethod)
    itkimgResampled = resampler.Execute(itkimage)  # 得到重新采样后的图像
    return itkimgResampled

def save_chkpoint(step, config, model, optimizer):
    model_dir = "%s_%s_%s" % (config.batch_size, config.input_size, config.output_size)
    checkpoint_dir = os.path.join(config.checkpoint_dir, 'checkpoint_'+config.structure, model_dir)
    model_name = "epoch_%s.pth.tar" % (step)
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    print("Model is saved at ",os.path.join(checkpoint_dir,model_name))
    state = {'epoch': step, 'state_dict': model.state_dict(), 'opt_dict': optimizer.state_dict()}
    torch.save(state, os.path.join(checkpoint_dir,model_name))

def save_files(predict, nii_info, structure):
    orig_size = [item.item() for item in nii_info["orig_size"]]
    label = resize(predict, orig_size, order=0, preserve_range=True)
    label = label.astype('int32')
    print("rename composed label统计 " + str(np.bincount(label.flatten())))
    output_dir = os.path.join('./saved_models/outcome/', structure,str(nii_info["name"])[2:-2],str(nii_info["name"])[2:-2]+'_pred.nii.gz')
    print('保存路径：', output_dir)
    # ref_affine = np.squeeze(nii_info['ref_affine'].cpu().byte().numpy()).astype(np.float)
    ref_affine = np.array(nii_info['ref_affine'][0,:,:])
    labeling_vol = nib.Nifti1Image(label, ref_affine)  # 将数组转化为核磁共振图像
    if not os.path.exists(os.path.join('./saved_models/outcome/', structure,str(nii_info["name"])[2:-2])):
        os.makedirs(os.path.join('./saved_models/outcome/', structure,str(nii_info["name"])[2:-2]))
    nib.save(labeling_vol, output_dir)

def save_files_sitk(predict, nii_info, structure , rename_map, out_path):
    orig_size = [item.item() for item in nii_info["orig_size"]]
    pre_image = sitk.GetImageFromArray(predict)
    resize_image = resize_image_itk(pre_image, orig_size, resamplemethod=sitk.sitkNearestNeighbor)

    # 去除小的连通分量
    resize_image_arr = sitk.GetArrayFromImage(resize_image)
    Removed_minor_cc_image = remove_minor_cc(resize_image_arr, rej_ratio=0.2, rename_map=rename_map)
    Removed_minor_cc_image = np.array(Removed_minor_cc_image)
    resize_image = sitk.GetImageFromArray(Removed_minor_cc_image)
    print('remove cc done....')

    Origin = [item.item() for item in nii_info["origin"]]
    Direction = [item.item() for item in nii_info["orig_direction"]]
    Spacing = [item.item() for item in nii_info["orig_spacing"]]
    resize_image.SetOrigin(Origin)
    resize_image.SetDirection(Direction)
    resize_image.SetSpacing(Spacing)
    composed_label_resz = sitk.GetArrayFromImage(resize_image)
    composed_label_resz = composed_label_resz.astype('int32')

    output_dir = os.path.join(out_path, structure, str(nii_info["name"])[2:-2],
                              str(nii_info["name"])[2:-2] + '_pred.nii.gz')
    print('保存路径：', output_dir)
    if not os.path.exists(os.path.join(out_path, structure, str(nii_info["name"])[2:-2])):
        os.makedirs(os.path.join(out_path, structure, str(nii_info["name"])[2:-2]))
    sitk.WriteImage(resize_image, output_dir)
    return composed_label_resz

def resize_sitk_compose(predict, nii_info):
    orig_size = [item.item() for item in nii_info["orig_size"]]
    pre_image = sitk.GetImageFromArray(predict)
    resize_image = resize_image_itk(pre_image, orig_size, resamplemethod=sitk.sitkNearestNeighbor)

    Origin = [item.item() for item in nii_info["origin"]]
    Direction = [item.item() for item in nii_info["orig_direction"]]
    Spacing = [item.item() for item in nii_info["orig_spacing"]]
    resize_image.SetOrigin(Origin)
    resize_image.SetDirection(Direction)
    resize_image.SetSpacing(Spacing)
    composed_label_resz = sitk.GetArrayFromImage(resize_image)
    composed_label_resz = composed_label_resz.astype('int32')

    return composed_label_resz

def add_window(WL, WW, image):
    '''
    :param WL: window center
    :param WW: window width
    :param image: image array
    :return:
    '''
    WLL = WL - (WW / 2)
    image = (image - WLL) / WW * 255
    image[image < 0] = 0
    image[image > 255] = 255
    image2 = np.zeros([image.shape[0], image.shape[1], image.shape[2]], dtype=np.uint8)
    image2[:, :, :] = image[:, :, :]
    return image2

def save_fps(respredict, output_name, mode=None):
    output_dir = os.path.join('../outcome/featuremaps', output_name)
    label = respredict[0]
    if mode == 'image':
        label = add_window(150, 1000, label)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        w, h, d = label.shape
        for ww in range(w):
            slice_lab = label[ww, :, :]
            save_path = os.path.join(output_dir, '{}.png'.format(str(ww)))
            pil_img = Image.fromarray(np.uint8(slice_lab))
            pil_img.save(save_path)
            # cv.imwrite(os.path.join(output_dir, '{}.jpg'.format(str(ww))), slice_lab)
    elif mode == 'label':
        label[label == 1] = 255
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        w, h, d = label.shape
        for ww in range(w):
            slice_lab = label[ww, :, :]
            save_path = os.path.join(output_dir, '{}.png'.format(str(ww)))
            pil_img = Image.fromarray(np.uint8(slice_lab))
            pil_img.save(save_path)
            # cv.imwrite(os.path.join(output_dir, '{}.jpg'.format(str(ww))), slice_lab)

def compute_sdf(img_gt, out_shape):
    """
    compute the signed distance map of binary mask
    input: segmentation, shape = (batch_size,c, x, y, z)
    output: the Signed Distance Map (SDM)
    sdf(x) = 0; x in segmentation boundary
             -inf|x-y|; x in segmentation
             +inf|x-y|; x out of segmentation
    normalize sdf to [-1,1]
    改过
    """

    img_gt = img_gt.astype(np.uint8)
    normalized_sdf = np.zeros(out_shape)

    for b in range(out_shape[0]): # batch size
        for c in range(out_shape[1]):
            posmask = img_gt[b].astype(bool)
            if posmask.any():
                negmask = ~posmask
                posdis = distance(posmask)
                negdis = distance(negmask)
                boundary = skimage_seg.find_boundaries(posmask, mode='inner').astype(np.uint8)
                sdf = (negdis-np.min(negdis))/(np.max(negdis)-np.min(negdis)) - (posdis-np.min(posdis))/(np.max(posdis)-np.min(posdis))
                sdf[boundary==1] = 0
                normalized_sdf[b][c] = sdf
                assert np.min(sdf) == -1.0, print(np.min(posdis), np.max(posdis), np.min(negdis), np.max(negdis))
                assert np.max(sdf) ==  1.0, print(np.min(posdis), np.min(negdis), np.max(posdis), np.max(negdis))

    return normalized_sdf

def compute_hsdf(img_gt, out_shape):
    """
    compute the herarchical signed distance map of binary mask
    input: segmentation, shape = (batch_size,c, x, y, z)
    sdf(x) = 0; x in segmentation boundary
             -inf|x-y|; x in segmentation
             +inf|x-y|; x out of segmentation
    normalize sdf to [-1,1] and discretize them to -1. -0.8 -0.6 ... 0.6 0.8 1.
    """

    img_gt = img_gt.astype(np.uint8)
    normalized_sdf = np.zeros((1,192,192,192),dtype='int32')

    for b in range(out_shape[0]): # batch size
        posmask = img_gt[b].astype(bool)
        if posmask.any(): # 或操作，任一个元素为True则输出True
            negmask = ~posmask
            posdis = distance(posmask)
            negdis = distance(negmask)
            boundary = skimage_seg.find_boundaries(posmask, mode='inner').astype(np.uint8)
            sdf = (negdis-np.min(negdis))/(np.max(negdis)-np.min(negdis))*negmask - (posdis-np.min(posdis))/(np.max(posdis)-np.min(posdis))*posmask
            sdf[boundary==1] = 0
            # boundary = skimage_seg.find_boundaries(posmask, mode='inner').astype(np.uint8)
            # sdf = negdis / np.max(negdis) - posdis / np.max(posdis)
            # sdf[boundary > 0] = 0
            hsdf = np.round_(sdf, decimals=1)
            r_hsdf = (hsdf * 10 + 10) // 2
            normalized_sdf[b] = r_hsdf
            # normalized_sdf[b] = hsdf
    return normalized_sdf

# Remove small connected components
def remove_minor_cc(vol_data, rej_ratio, rename_map):
    """Remove small connected components refer to rejection ratio"""
    """Usage
        # rename_map = [0, 205, 420, 500, 550, 600, 820, 850]
        # nii_path = '/home/xinyang/project_xy/mmwhs2017/dataset/ct_output/test/test_4.nii'
        # vol_file = nib.load(nii_path)
        # vol_data = vol_file.get_data().copy()
        # ref_affine = vol_file.affine
        # rem_vol = remove_minor_cc(vol_data, rej_ratio=0.2, class_n=8, rename_map=rename_map)
        # # save
        # rem_path = 'rem_cc.nii'
        # rem_vol_file = nib.Nifti1Image(rem_vol, ref_affine)
        # nib.save(rem_vol_file, rem_path)

        #===# possible be parallel in future
    """

    rem_vol = copy.deepcopy(vol_data)
    class_n = len(rename_map)
    print(f"renamemap:{rename_map}")
    print(f"class_n:{class_n}")
    # retrieve all classes
    for c in range(1, class_n):  #不包含背景类
        print ('processing class %d...' % c)
        class_idx = (vol_data==rename_map[c])*1
        class_vol = np.sum(class_idx)
        # print("第",c,"类的个数", class_vol)
        s=np.ones((3,3,3))#在3D中应该是27邻域
        labeled_cc, num_cc = measurements.label(input=class_idx,structure=s)#num_cc是连通分量个数
        print("第{}类连通分量个数为{}".format(c,num_cc))


        # retrieve all connected components in this class
        for cc in range(1, num_cc+1):
            # print(cc)
            single_cc = ((labeled_cc==cc)*1)

            # print("single_cc",single_cc)
            single_vol = np.sum(single_cc)
            # remove if too small
            if single_vol / (class_vol*1.0) < rej_ratio:
                rem_vol[labeled_cc==cc] = 0             #0还是背景
    return rem_vol

def get_skeleton_label(input, out_shape ,mode = None):
    """
    get the skeleton of binary mask
    input: groundtruth label, shape = (batch_size,c, x, y, z)
    output: the skeleton

    """

    input = np.array(input).astype(int)
    output_skeleton = np.zeros(out_shape)

    if mode == 'train':
        for b in range(out_shape[0]):  # batch size
            for c in range(out_shape[1]):
                label_input = input[b]
                cenline_image = skeletonize_3d(label_input)
                output_skeleton[b][c] = cenline_image
    elif mode == 'valid':
        for b in range(out_shape[0]):  # batch size
            for c in range(out_shape[1]):
                label_input = input[b][c]
                cenline_image = skeletonize_3d(label_input)
                output_skeleton[b][c] = cenline_image
    return output_skeleton

