
import os
import torch
import math
import visdom
from torch.utils.data import DataLoader,Dataset
import argparse
import numpy as np
from tqdm import tqdm
from skimage.morphology import skeletonize_3d
import torch.optim as optim

from Datasets.Cardiac_Contextual_SDM import Cardiac2020_base
from utils.transform import Cardiac_transform

from utils.evaluation import AverageMeter
from utils.binary import assd
from utils.measures import dc,jc,hd
from utils.losses.dice_loss import dice_loss

from torch.optim.lr_scheduler import StepLR
from utils.utils import save_chkpoint,save_files_sitk,compute_hsdf,compute_sdf,resize_sitk_compose

# from Models.SCNN.vnet_FOSC_SCNN import VNet_contextual_sdm #不敢动A
from Models.vnet.vnet_contextual_sdm import VNet_contextual_sdm

import torch.nn.functional as F
from medpy import metric

import warnings
warnings.filterwarnings("ignore")

def train(train_loader, model, criterion, optimizer, args, epoch):
    losses = AverageMeter()

    model.train()
    for step, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
        x = batch['image']
        y = batch['label']
        image = x.float().to('cuda' if torch.cuda.is_available() else 'cpu')
        target = y.long().to('cuda' if torch.cuda.is_available() else 'cpu')

        out_dis, out_seg = model(image)

        with torch.no_grad():
            gt_dis = compute_sdf(target.cpu().numpy(), out_dis.shape)
            # print('np.max(gt_dis), np.min(gt_dis): ', np.max(gt_dis), np.min(gt_dis))
            gt_dis = torch.from_numpy(gt_dis).float().to('cuda' if torch.cuda.is_available() else 'cpu')
            gt_dis_prob = 1.0 / (1.0 + torch.exp(1500 * gt_dis))
            gt_dis_dice = dice_loss(gt_dis_prob[:, 0, :, :, :], target == 1)
            # gt_dis_dice loss should be <= 0.05 (Dice Score>0.95), which means the pre-computed SDF is right.
            # print('check gt_dis; dice score = ', 1 - gt_dis_dice.cpu().numpy())

        # compute dis loss
        loss_l1 = torch.norm(out_dis - gt_dis, 1) / torch.numel(out_dis)
        # SDF Prediction -> heaviside function [0,1] -> Dice loss
        # outputs_soft = 1.0 / (1.0 + torch.exp(1500*out_dis)) # will cause NAN Error!
        outputs_soft = torch.sigmoid(-1500 * out_dis)
        loss_dis_dice = dice_loss(outputs_soft[:, 0, :, :, :], target == 1)

        # compute seg loss
        # compute CE + Dice loss
        # loss_ce = F.cross_entropy(out_seg, target)
        seg_out_soft = F.softmax(out_seg, dim=1)
        loss_seg_dice = dice_loss(seg_out_soft[:, 0, :, :, :], target == 1)

        alpha = 0.5
        # loss = alpha * (loss_l1 + loss_dis_dice) + (1. - alpha) * (loss_ce + loss_seg_dice)
        loss = alpha * (loss_l1 + loss_dis_dice) + (1. - alpha) * (loss_seg_dice)

        if torch.isnan(out_dis).any():
            print('net output has NAN!!!')
            exit()

        losses.update(loss.data, image.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % (math.ceil(float(len(train_loader.dataset))/args.batch_size)) == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {losses.avg:.6f}\tLoss_l1:{loss_l1:.6f}\tLoss_dis_dice:{loss_dis_dice:.6f}\tLoss_seg_dice:{loss_seg_dice:.6f}'.format(
                epoch, step * len(image), len(train_loader.dataset),
                100. * step / len(train_loader), losses=losses ,loss_l1 = loss_l1,loss_dis_dice=loss_dis_dice,loss_seg_dice= loss_seg_dice))

    print('The average loss:{losses.avg:.4f}'.format(losses=losses))
    return losses.avg

def valid(valid_loader, model, criterion, optimizer, args, epoch, minloss):
    val_losses = AverageMeter()
    val_dice = AverageMeter()
    val_jaccard = AverageMeter()
    val_hd = AverageMeter()

    score_map = np.zeros((args.output_channel - 1, args.input_size, args.input_size, args.input_size)).astype(np.float32)

    model.eval()
    with torch.no_grad():
        for step, batch in tqdm(enumerate(valid_loader), total=len(valid_loader)):
            t = batch['image']
            k = batch['resize_label']
            orig_k = batch['label']
            nii_info = batch['info']

            image = t.float().to('cuda' if torch.cuda.is_available() else 'cpu')
            target = k.long().to('cuda' if torch.cuda.is_available() else 'cpu')
            orig_target = orig_k.long().to('cuda' if torch.cuda.is_available() else 'cpu')

            out_dist, out_seg = model(image)

            gt_dis = compute_sdf(target.cpu().numpy(), out_dist.shape)
            # print('np.max(gt_dis), np.min(gt_dis): ', np.max(gt_dis), np.min(gt_dis))
            gt_dis = torch.from_numpy(gt_dis).float().to('cuda' if torch.cuda.is_available() else 'cpu')
            gt_dis_prob = 1.0 / (1.0 + torch.exp(1500 * gt_dis))
            gt_dis_dice = dice_loss(gt_dis_prob[:, 0, :, :, :], target == 1)
            # gt_dis_dice loss should be <= 0.05 (Dice Score>0.95), which means the pre-computed SDF is right.
            # print('check gt_dis; dice score = ', 1 - gt_dis_dice.cpu().numpy())

            loss_l1 = torch.norm(out_dist - gt_dis, 1) / torch.numel(out_dist)
            # SDF Prediction -> heaviside function [0,1] -> Dice loss
            # outputs_soft = 1.0 / (1.0 + torch.exp(1500*out_dis)) # will cause NAN Error!
            outputs_soft = torch.sigmoid(-1500 * out_dist)
            loss_dis_dice = dice_loss(outputs_soft[:, 0, :, :, :], target == 1)

            seg_out_soft = F.softmax(out_seg, dim=1)
            loss_seg_dice = dice_loss(seg_out_soft[:, 0, :, :, :], target == 1)

            alpha = 0.5
            # loss = alpha * (loss_l1 + loss_dis_dice) + (1. - alpha) * (loss_ce + loss_seg_dice)
            val_loss = alpha * (loss_l1 + loss_dis_dice) + (1. - alpha) * (loss_seg_dice)
            val_losses.update(val_loss.data, image.size(0))

            # metrics
            y = torch.sigmoid(-1500 * out_dist)
            y = y.cpu().data.numpy()
            y = y[0, :, :, :, :]

            output_arr = (y > 0.5).astype(score_map.dtype).squeeze().astype(np.uint8)
            label_arr = np.squeeze(orig_target.cpu().numpy()).astype(np.uint8)

            composed_label_resz = resize_sitk_compose(output_arr, nii_info)

            jaccard = jc(composed_label_resz, label_arr)
            hd_distance = hd(composed_label_resz, label_arr)
            # hd_distance = 0.0
            dice = dc(composed_label_resz, label_arr)
            val_dice.update(dice, image.size(0))
            val_jaccard.update(jaccard, image.size(0))
            val_hd.update(hd_distance, image.size(0))

            if step % (math.ceil(float(len(valid_loader.dataset)) / args.batch_size)) == 0:
                print('Valid Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {losses.avg:.6f}'.format(
                    epoch, step * len(image), len(valid_loader.dataset), 100. * step / len(valid_loader),
                    losses=val_losses))

    print('The Mean Average Dice score: {val_dice.avg: .4f}; '
          'The Mean Average Jaccard score: {val_jaccard.avg: .4f}; '
          'The Mean Average Hausdorff Distance: {val_hd.avg: .4f}; '
        .format(
           val_dice=val_dice, val_jaccard=val_jaccard, val_hd=val_hd))

    if val_losses.avg < min(minloss):
        minloss.append(val_losses.avg)
        print(minloss)
        checkpoint_dir = os.path.join('./saved_models/Cardiac2020/checkpoint/best_model', 'checkpoint_' + args.structure, args.dir_name)
        modelname =  os.path.join(checkpoint_dir,'min_loss_Cardiac2020_checkpoint.pth.tar')
        print('the best model will be saved at {}'.format(modelname))
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)
        state = {'epoch': epoch, 'state_dict': model.state_dict(), 'opt_dict': optimizer.state_dict()}
        torch.save(state, modelname)
    return val_losses.avg, val_dice.avg

def test(test_loader, model, args ,use_best_model=False):
    dice_list = []
    jaccard_list = []
    hd_list = []
    score_map = np.zeros((args.output_channel - 1, args.input_size, args.input_size, args.input_size)).astype(
        np.float32)

    if use_best_model:
        checkpoint_dir = os.path.join('./saved_models/Cardiac2020/checkpoint/best_model',
                                      'checkpoint_' + args.structure, args.dir_name)
        modelname = os.path.join(checkpoint_dir, 'min_loss_Cardiac2020_checkpoint.pth.tar')
        # modelname = os.path.join(args.checkpoint_dir,'best_model','checkpoint_'+str(args.structure),'min_loss_Cardiac2020_checkpoint.pth.tar')
    else:
        modelname = args.resume

    if os.path.isfile(modelname):
        print("=> Loading checkpoint '{}'".format(modelname))
        checkpoint = torch.load(modelname)
        model.load_state_dict(checkpoint['state_dict'])
        print("=> Loaded saved the best model at (epoch {})".format(checkpoint['epoch']))
    else:
        print("=> No checkpoint found at '{}'".format(modelname))

    model.eval()
    with  torch.no_grad():
        for step, batch in tqdm(enumerate(test_loader), total=len(test_loader)):
            img = batch['image']
            lab = batch['label']
            nii_info = batch["info"]

            image = img.float().to('cuda' if torch.cuda.is_available() else 'cpu')
            target = lab.long().to('cuda' if torch.cuda.is_available() else 'cpu')

            out_dist, out_seg = model(image)

            # metrics
            y = torch.sigmoid(-1500 * out_dist)
            y = y.cpu().data.numpy()
            y = y[0, :, :, :, :]

            output_arr = (y > 0.5).astype(score_map.dtype).squeeze().astype(np.uint8)
            label_arr = np.squeeze(target.cpu().numpy()).astype(np.uint8)

            # 保存预测结果
            print("composed label= ", str(np.unique(output_arr)))
            print("composed label统计 ", str(np.bincount(output_arr.flatten())))
            for i in range(len(args.rename_map)):
                output_arr[output_arr == i] = args.rename_map[i]
            output_arr = output_arr.astype('int16')

            composed_label_resz = save_files_sitk(output_arr, nii_info, args.structure, args.rename_map,args.output_dir)

            # metrics
            jaccard = jc(composed_label_resz, label_arr)
            hd_distance = hd(composed_label_resz, label_arr)
            dice = dc(composed_label_resz, label_arr)

            dice_list.append(dice)
            jaccard_list.append(jaccard)
            hd_list.append(hd_distance)
        del image, target

    dice_mean = np.average(dice_list)
    dice_std = np.std(dice_list)

    jaccard_mean = np.average(jaccard_list)
    jaccard_std = np.std(jaccard_list)

    hd_mean = np.average(hd_list)
    hd_std = np.std(hd_list)

    print('The mean Dice: {dice_mean: .4f}; The Dice std: {dice_std: .4f}'.format(
           dice_mean=dice_mean, dice_std=dice_std))
    print('The mean Jaccard: {jaccard_mean: .4f}; The Jaccard std: {jaccard_std: .4f}'.format(
        jaccard_mean=jaccard_mean, jaccard_std=jaccard_std))
    print('The mean Hausdorff Distance: {hd_mean: .4f}; The Hausdorff Distanc std: {hd_std: .4f}'.format(
        hd_mean=hd_mean, hd_std=hd_std))

(torch.cuda.is_available() and torch.cuda.set_device(0))
print("Using GPU ", 0)
BATCH_SIZE = 1

def main(args):
    minloss = [1.0]
    start_epoch = args.start_epoch

    # loading the dataset
    print('loading the dataset ...')
    small_flag = False
    if not small_flag:
        train_dataset = Cardiac2020_base(root_dir='./folds/fold0/trainset/image_ao_bbox',
                                    args=args,
                                    transform=Cardiac_transform, phase='train')

        train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
        valid_dataset = Cardiac2020_base(root_dir=args.testdata_directory,
                                    args=args,
                                    transform=Cardiac_transform, phase='valid')

        valid_dataloader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
    else:
        train_dataset = Cardiac2020_base(root_dir='/home/amax/xiangxi-ubuntu/xiangxi/heart/bbox/small_ao_bbox/image_ao_bbox',
                                     args=args,
                                    transform=Cardiac_transform, phase='train')
        train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
        valid_dataset = Cardiac2020_base(root_dir='/home/amax/xiangxi-ubuntu/xiangxi/heart/bbox/small_ao_bbox/image_ao_bbox',
                                    args=args,
                                    transform=Cardiac_transform, phase='valid')
        valid_dataloader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)

    print('Loading is done\n')
    # Define model
    model = VNet_contextual_sdm(n_channels=1, n_classes=args.output_channel-1, normalization='groupnorm', has_dropout=True).to('cuda' if torch.cuda.is_available() else 'cpu')

    # collect the number of parameters in the network
    print("------------------------------------------")
    print("Network Architecture of Model VNet:")
    num_para = 0
    for name, param in model.named_parameters():
        num_mul = 1
        for x in param.size():
            num_mul *= x
        num_para += num_mul
    # print(model)
    print("Number of trainable parameters {0} in Model".format(num_para))
    print("------------------------------------------")

    # Define optimizers and loss function
    optimizer = optim.SGD(model.parameters(),lr=args.lr_rate, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = StepLR(optimizer, step_size=20, gamma=0.1)
    criterion = None

    # resume
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> Loading checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume)
            start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['opt_dict'])
            print("=> Loaded checkpoint (epoch {})".format(checkpoint['epoch']))
    else:
        print("=> No checkpoint found at '{}'".format(args.resume))
    # visualiser
    # vis = visdom.Visdom(env='CA-net')

    print("Start training ...")
    for epoch in range(start_epoch + 1, args.epochs + 1):
        scheduler.step()
        train_avg_loss = train(train_dataloader, model, criterion, optimizer, args, epoch)
        val_avg_loss, val_placenta_dice = valid(valid_dataloader, model, criterion, optimizer, args, epoch, minloss)

        # save models
        if epoch != 0 and epoch % args.save_intval == 0:
            save_chkpoint(epoch, args, model, optimizer)

def test_main(args,use_best_model=False):
    test_dataset = Cardiac2020_base(root_dir=args.testdata_directory,
                               args=args,transform=Cardiac_transform, phase='test')
    # test_dataset = Cardiac2020_base(root_dir='/home/amax/xiangxi-ubuntu/xiangxi/heart/bbox/small_ao_bbox/image_ao_bbox',
    #                            args=args,transform=Cardiac_transform, phase='test')
    test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
    model = VNet_contextual_sdm(n_channels=1, n_classes=args.output_channel-1, normalization='groupnorm', has_dropout=True).to('cuda' if torch.cuda.is_available() else 'cpu')
    test(test_dataloader,model,args,use_best_model=use_best_model)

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
                        default='./folds/fold0/trainset/image_ao_bbox',
                        help='directory of image data')
    parser.add_argument('--structure', type=str, default='AO', help='structure:EE/LA/SVC/AO/RA/RV/LV/PA')
    parser.add_argument('--testdata_directory', type=str,
                        default='./folds/fold0/valset/image_ao_bbox',
                        help='directory of testdata')
    parser.add_argument('--checkpoint_dir', type=str, default='./saved_models/Cardiac2020/checkpoint',
                        help='directory of checkpoint')
    parser.add_argument('--lr_rate', type=float, default=0.01, help='learning rate')
    parser.add_argument('--weight_decay', default=1e-8, type=float, help='weights regularizer')
    parser.add_argument('--beta1', type=float, default=0.5, help='momentum term of Adam')
    parser.add_argument('--epochs', type=int, default=52, help='number of epochs')
    parser.add_argument('--save_intval', type=int, default=2, help='model save interval')
    parser.add_argument('--start_epoch', type=int, default=52, help='start epoch')
    parser.add_argument('--resume', type=str, default=None, help='model path')
    parser.add_argument('--output_dir', type=str, default='./saved_models/outcome/', help='saved model path')
    parser.add_argument('--dir_name', type=str, default='vnet_contextual_SDM_SCNN', help='saved model name')

    args = parser.parse_args()

    print("Input arguments:")
    for key, value in vars(args).items():
        print("{:16} {}".format(key, value))

    Rename_map = [0, 32, 64, 96, 128, 160, 192, 224, 255]
    STRUCTRUE = ['bg', 'LA', 'SVC', 'AO', 'RA', 'RV', 'LV', 'EE', 'PA']
    args.rename_map = [0]
    args.rename_map.append(Rename_map[STRUCTRUE.index(args.structure)])

    save_dir = os.path.join(args.checkpoint_dir, args.dir_name, 'checkpoint_'+args.structure )
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)

    args.checkpoint_dir = os.path.join(args.checkpoint_dir,args.dir_name)
    args.output_dir = os.path.join(args.output_dir,args.dir_name)

    if args.start_epoch > 0:
        args.resume = os.path.join(save_dir,"%s_%s_%s" % (BATCH_SIZE, args.input_size,args.output_size),
                                  "epoch_%s.pth.tar" % (args.start_epoch))

    # main(args)
#     test_main(args=args,use_best_model=False)

if __name__ == "__main__":
    main(args)
if __name__ == "__main__":
    if args.phase.strip().lower()=="test":
        __run_test = test_main(args,use_best_model=False)
    else:
        main(args)
