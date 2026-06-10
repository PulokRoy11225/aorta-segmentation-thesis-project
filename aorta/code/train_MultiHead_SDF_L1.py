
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

from Datasets.Cardiac2020 import Cardiac2020_base
from utils.transform import Cardiac_transform

from utils.evaluation import AverageMeter
from utils.binary import assd
from utils.measures import dc,jc,hd
from utils.losses.dice_loss import dice_loss

from torch.optim.lr_scheduler import StepLR
from utils.utils import save_chkpoint,save_files,save_files_sitk,compute_hsdf,compute_sdf,resize_sitk_compose

from Models.vnet.vnet_MultiHead import VNetMultiHead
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
        image = x.float().cuda()
        target = y.long().cuda()

        outputs, out_dis = model(image)
        out_dis = torch.tanh(out_dis)

        with torch.no_grad():
            gt_dis = compute_sdf(target.cpu().numpy(), out_dis.shape)
            gt_dis = torch.from_numpy(gt_dis).float().cuda()

        # compute CE + Dice loss
        loss_ce = F.cross_entropy(outputs, target)
        outputs_soft = F.softmax(outputs, dim=1)
        loss_dice = dice_loss(outputs_soft[:, 1, :, :, :], target == 1)
        # compute L1 Loss
        loss_dist = torch.norm(out_dis - gt_dis, 1) / torch.numel(out_dis)

        loss = loss_ce + loss_dice + loss_dist
        # loss = loss_ce + loss_dice 
        losses.update(loss.data, image.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % (math.ceil(float(len(train_loader.dataset))/args.batch_size)) == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {losses.avg:.6f}\tLoss_ce:{loss_ce:.6f}\tLoss_dice:{loss_dice:.6f}'.format(
                epoch, step * len(image), len(train_loader.dataset),
                100. * step / len(train_loader), losses=losses ,loss_ce = loss_ce,loss_dice=loss_dice, loss_dist=None))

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
            orig_k = batch['label']
            k = batch['resize_label']
            nii_info = batch["info"]

            image = t.float().cuda()
            target = k.long().cuda()
            orig_target = orig_k.long().cuda()
           

            y1, out_dist = model(image)

            gt_dis = compute_sdf(target.cpu().numpy(), out_dist.shape)
            
            # gt_dis = compute_sdf(target_resized.cpu().numpy(), out_dist.shape)
            gt_dis = torch.from_numpy(gt_dis).float().cuda()

            # compute CE + Dice loss
            loss_ce = F.cross_entropy(y1, target)
            outputs_soft = F.softmax(y1, dim=1)
            loss_dice = dice_loss(outputs_soft[:, 1, :, :, :], target == 1)
            # compute L1 Loss
            loss_dist = torch.norm(out_dist - gt_dis, 1) / torch.numel(out_dist)

            val_loss = loss_ce + loss_dice+ loss_dist
            val_losses.update(val_loss.data, image.size(0))

            print(y1.shape, out_dist.shape) # ([1, 2, 112, 112, 80]) ([1, 1, 112, 112, 80])
            y = F.softmax(y1, dim=1)
            y = y.cpu().data.numpy()
            y = y[0, :, :, :, :]
            label_map = np.argmax(y, axis=0)

            # metrics
            output_arr = label_map.astype(score_map.dtype).squeeze().astype(np.uint8)
            label_arr = np.squeeze(orig_target.cpu().numpy()).astype(np.uint8)

            composed_label_resz = resize_sitk_compose(output_arr, nii_info)

            jaccard = jc(composed_label_resz, label_arr)
            # hd_distance = hd(output_arr, label_arr)
            hd_distance = 0.0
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

            image = img.float().cuda()
            target = lab.long().cuda()

            y1, out_dist = model(image)

            # print(y1.shape, out_dist.shape) # ([1, 2, 112, 112, 80]) ([1, 1, 112, 112, 80])
            y = F.softmax(y1, dim=1)
            y = y.cpu().data.numpy()
            y = y[0, :, :, :, :]
            label_map = np.argmax(y, axis=0)

            # metrics
            output_arr = label_map.astype(score_map.dtype).squeeze().astype(np.uint8)
            label_arr = np.squeeze(target.cpu().numpy()).astype(np.uint8)

            # 保存预测结果
            print("composed label= ", str(np.unique(output_arr)))
            print("composed label统计 ", str(np.bincount(output_arr.flatten())))
            for i in range(len(args.rename_map)):
                output_arr[output_arr == i] = args.rename_map[i]
            output_arr = output_arr.astype('int16')

            composed_label_resz = save_files_sitk(output_arr, nii_info, args.structure, args.rename_map,
                                                  args.output_dir)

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

torch.cuda.set_device(0)
print("Using GPU ", 0)
BATCH_SIZE = 1

def main(args):
    minloss = [1.0]
    start_epoch = args.start_epoch

    # loading the dataset
    print('loading the dataset ...')
    small_flag = False
    if not small_flag:
        train_dataset = Cardiac2020_base(root_dir='/home/zhanbei/dataset_osc_pro/train/image_ao_bbox',
                                    args=args,
                                    transform=Cardiac_transform, phase='train')

        train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
        valid_dataset = Cardiac2020_base(root_dir='/home/zhanbei/dataset_osc_pro/validdata/image_ao_bbox',
                                    args=args,
                                    transform=Cardiac_transform, phase='valid')

        valid_dataloader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
    else:
        train_dataset = Cardiac2020_base(root_dir='/home/zhanbei/dataset_osc_pro/osc_test_data/image_ao_bbox',
                                     args=args,
                                    transform=Cardiac_transform, phase='train')
        train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
        valid_dataset = Cardiac2020_base(root_dir='/home/zhanbei/dataset_osc_pro/validdata/image_ao_bbox',
                                    args=args,
                                    transform=Cardiac_transform, phase='valid')
        valid_dataloader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)

    print('Loading is done\n')
    # Define model
    model = VNetMultiHead(n_channels=1, n_classes=args.output_channel, normalization='groupnorm', has_dropout=True).cuda()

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
    test_dataset = Cardiac2020_base(root_dir='/home/zhanbei/dataset_osc_pro/osc_test_data/image_ao_bbox',
                               args=args,transform=Cardiac_transform, phase='test')
    test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
    model = VNetMultiHead(n_channels=1, n_classes=args.output_channel, normalization='groupnorm', has_dropout=True).cuda()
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
                        default='/home/zhanbei/dataset_osc_pro/train/image_ao_bbox',
                        help='directory of image data')
    parser.add_argument('--structure', type=str, default='AO', help='structure:EE/LA/SVC/AO/RA/RV/LV/PA')
    parser.add_argument('--testdata_directory', type=str,
                        default='/home/zhanbei/dataset_osc_pro/osc_test_data/image_ao_bbox',
                        help='directory of testdata')
    parser.add_argument('--checkpoint_dir', type=str, default='./saved_models/Cardiac2020/checkpoint',
                        help='directory of checkpoint')
    parser.add_argument('--lr_rate', type=float, default=0.001, help='learning rate')
    parser.add_argument('--weight_decay', default=1e-8, type=float, help='weights regularizer')
    parser.add_argument('--beta1', type=float, default=0.5, help='momentum term of Adam')
    parser.add_argument('--epochs', type=int, default=80, help='number of epochs')
    parser.add_argument('--save_intval', type=int, default=5, help='model save interval')
    parser.add_argument('--start_epoch', type=int, default=70, help='start epoch')
    parser.add_argument('--resume', type=str, default=None, help='model path')
    parser.add_argument('--dir_name', type=str, default='vnet_MultiHead_SDF', help='saved model name')
    parser.add_argument('--output_dir', type=str, default='./saved_models/outcome/', help='saved model path')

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

    args.checkpoint_dir = os.path.join(args.checkpoint_dir, args.dir_name)
    args.output_dir = os.path.join(args.output_dir, args.dir_name)

    if args.start_epoch > 0:
        args.resume = os.path.join(save_dir,"%s_%s_%s" % (BATCH_SIZE, args.input_size,args.output_size),
                                  "epoch_%s.pth.tar" % (args.start_epoch))

    # main(args)
    test_main(args=args,use_best_model=False)
