"""
DHA-GAN 训练脚本
Loss: GAN + 7*L1 + 3*VGG + 3*Color
Model selection: best PSNR on validation set
"""
# py libs
import os
import sys
import glob
import yaml
import argparse
import time
import numpy as np
from PIL import Image
from ntpath import basename
# pytorch libs
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
# local libs
from nets.commons import Weights_Normal, VGG19_PercepLoss
from nets.dhagan import GeneratorDHAGAN, DiscriminatorDHAGAN
from utils.data_utils import GetTrainingPairs, GetValImage
sys.path.insert(0, "Evaluation")
from Evaluation.imqual_utils import getPSNR

## get configs and training options
parser = argparse.ArgumentParser()
# parser.add_argument("--cfg_file", type=str, default="configs/train_euvp.yaml")
parser.add_argument("--cfg_file", type=str, default="configs/train_euvp200.yaml")
parser.add_argument("--epoch", type=int, default=0, help="which epoch to start from")
parser.add_argument("--num_epochs", type=int, default=201, help="number of epochs of training (default=201)")
parser.add_argument("--batch_size", type=int, default=4, help="size of the batches (default=4)")
parser.add_argument("--lr", type=float, default=0.0003, help="adam: learning rate")
parser.add_argument("--b1", type=float, default=0.5, help="adam: decay of 1st order momentum")
parser.add_argument("--b2", type=float, default=0.99, help="adam: decay of 2nd order momentum")
parser.add_argument("--best_psnr", type=float, default=0, help="initial best PSNR for model selection (default=0.0)")
parser.add_argument("--val_data_dir", type=str, default="../dataset/EUVP-200/EUVP-200/raw-200/",
                    help="validation input images for best model selection")
parser.add_argument("--val_gt_dir", type=str, default="../dataset/EUVP-200/EUVP-200/ref-200/",
                    help="validation ground truth images for best model selection")

args = parser.parse_args()

## training params
start_epoch = args.epoch
num_epochs = args.num_epochs
batch_size = args.batch_size
lr_rate, lr_b1, lr_b2 = args.lr, args.b1, args.b2
best_psnr = args.best_psnr

# load the data config file
with open(args.cfg_file, encoding='utf-8') as f:
    cfg = yaml.load(f, Loader=yaml.FullLoader)
dataset_name = cfg["dataset_name"]
dataset_path = cfg["dataset_path"]
channels = cfg["chans"]
img_width = cfg["im_width"]
img_height = cfg["im_height"]
val_interval = cfg["val_interval"]
ckpt_interval = cfg["ckpt_interval"]

## create dirs
samples_dir = os.path.join("samples/DHAGAN/", dataset_name)
checkpoint_dir = os.path.join("checkpoints/DHAGAN/", dataset_name)
os.makedirs(samples_dir, exist_ok=True)
os.makedirs(checkpoint_dir, exist_ok=True)

""" DHA-GAN specifics: loss functions and patch-size
-----------------------------------------------------"""
Adv_cGAN = torch.nn.MSELoss()
L1_G = torch.nn.L1Loss()
L_vgg = VGG19_PercepLoss()
lambda_1, lambda_con, lambda_col = 7, 3, 3
patch = (1, img_height // 16, img_width // 16)

# Initialize generator and discriminator
generator = GeneratorDHAGAN()
discriminator = DiscriminatorDHAGAN()

# see if cuda is available
if torch.cuda.is_available():
    generator = generator.cuda()
    discriminator = discriminator.cuda()
    Adv_cGAN.cuda()
    L1_G = L1_G.cuda()
    L_vgg = L_vgg.cuda()
    Tensor = torch.cuda.FloatTensor
else:
    Tensor = torch.FloatTensor

# Initialize weights or load pretrained models
if args.epoch == 0:
    generator.apply(Weights_Normal)
    discriminator.apply(Weights_Normal)
else:
    generator.load_state_dict(torch.load("checkpoints/DHAGAN/%s/generator_%d.pth" % (dataset_name, args.epoch)))
    discriminator.load_state_dict(torch.load("checkpoints/DHAGAN/%s/discriminator_%d.pth" % (dataset_name, start_epoch)))
    print("Loaded model from epoch %d" % start_epoch)

# Optimizers
optimizer_G = torch.optim.Adam(generator.parameters(), lr=lr_rate, betas=(lr_b1, lr_b2))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=lr_rate, betas=(lr_b1, lr_b2))

## Data pipeline
transforms_ = [
    transforms.Resize((img_height, img_width), Image.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
]

dataloader = DataLoader(
    GetTrainingPairs(dataset_path, dataset_name, transforms_=transforms_),
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,
)

val_dataloader = DataLoader(
    GetValImage(dataset_path, dataset_name, transforms_=transforms_, sub_dir='validation'),
    batch_size=4,
    shuffle=True,
    num_workers=0,
)

## ==========================================
## 日志功能
## ==========================================
log_file = open("log_dhagan.txt", "a")
def log(msg):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    line = "[%s] %s" % (timestamp, msg)
    print(line)
    log_file.write(line + "\n")
    log_file.flush()

log(">>> Initial best PSNR: %.2f" % best_psnr)

# 预加载测试集配对数据到内存（用于最佳模型选择）
val_input_files = sorted(glob.glob(os.path.join(args.val_data_dir, "*.*")))
val_gt_files = sorted(glob.glob(os.path.join(args.val_gt_dir, "*.*")))
val_gt_map = {basename(p).split('.')[0]: p for p in val_gt_files}
val_transform = transforms.Compose(transforms_)

val_tensor_A = []
val_tensor_B = []
for inp_path in val_input_files:
    fname = basename(inp_path).split('.')[0]
    if fname not in val_gt_map:
        continue
    val_tensor_A.append(val_transform(Image.open(inp_path)))
    val_tensor_B.append(val_transform(Image.open(val_gt_map[fname])))
val_tensor_A = torch.stack(val_tensor_A).split(batch_size)
val_tensor_B = torch.stack(val_tensor_B).split(batch_size)
log("Loaded %d validation pairs from test_samples" % sum(v.size(0) for v in val_tensor_A))

## Training pipeline
for epoch in range(start_epoch, num_epochs):
    for i, batch in enumerate(dataloader):
        # Model inputs
        imgs_distorted = batch["A"].type(Tensor)
        imgs_good_gt = batch["B"].type(Tensor)
        # Adversarial ground truths
        valid = torch.ones((imgs_distorted.size(0), *patch), device=imgs_distorted.device)
        fake = torch.zeros((imgs_distorted.size(0), *patch), device=imgs_distorted.device)

        ## Train Discriminator
        optimizer_D.zero_grad()
        imgs_fake = generator(imgs_distorted)
        pred_real = discriminator(imgs_good_gt, imgs_distorted)
        loss_real = Adv_cGAN(pred_real, valid)
        pred_fake = discriminator(imgs_fake, imgs_distorted)
        loss_fake = Adv_cGAN(pred_fake, fake)
        # Total loss: real + fake (standard PatchGAN)
        loss_D = 0.5 * (loss_real + loss_fake) * 10.0
        loss_D.backward()
        optimizer_D.step()

        ## Train Generator
        optimizer_G.zero_grad()
        imgs_fake = generator(imgs_distorted)
        pred_fake = discriminator(imgs_fake, imgs_distorted)
        loss_GAN = Adv_cGAN(pred_fake, valid)
        loss_1 = L1_G(imgs_fake, imgs_good_gt)
        loss_con = L_vgg(imgs_fake, imgs_good_gt)
        loss_color = 1 - F.cosine_similarity(imgs_fake, imgs_good_gt, dim=1).mean()
        # Total loss
        loss_G = loss_GAN + lambda_1 * loss_1 + lambda_con * loss_con + lambda_col * loss_color
        loss_G.backward()
        optimizer_G.step()

        ## Print log
        if not i % 50:
            msg = "[Epoch %d/%d: batch %d/%d] [DLoss: %.3f, GLoss: %.3f, AdvLoss: %.3f]" \
                  % (epoch, num_epochs, i, len(dataloader),
                     loss_D.item(), loss_G.item(), loss_GAN.item())
            sys.stdout.write("\r" + msg)
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            log_file.write("[%s] %s\n" % (timestamp, msg))
            log_file.flush()

        ## If at sample interval save image
        batches_done = epoch * len(dataloader) + i
        if batches_done % val_interval == 0:
            imgs = next(iter(val_dataloader))
            imgs_val = imgs["val"].type(Tensor)
            imgs_gen = generator(imgs_val)
            img_sample = torch.cat((imgs_val.data, imgs_gen.data), -2)
            save_image(img_sample, "samples/DHAGAN/%s/%s.png" % (dataset_name, batches_done), nrow=5, normalize=True)

    ## ==========================================
    ## 验证阶段：计算PSNR，只保存最优权重
    ## ==========================================
    generator.eval()
    psnrs = []
    with torch.no_grad():
        for vA, vB in zip(val_tensor_A, val_tensor_B):
            val_input = vA.cuda() if torch.cuda.is_available() else vA
            val_gt = vB.cuda() if torch.cuda.is_available() else vB
            val_gen = generator(val_input)
            for j in range(val_gen.size(0)):
                gen_np = ((val_gen[j] + 1) / 2 * 255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
                gt_np = ((val_gt[j] + 1) / 2 * 255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
                psnr_val = getPSNR(
                    np.array(Image.fromarray(gt_np).convert("L")),
                    np.array(Image.fromarray(gen_np).convert("L"))
                )
                psnrs.append(psnr_val)
    avg_psnr = sum(psnrs) / len(psnrs)
    generator.train()

    log("[Epoch %d] Val PSNR: %.2f | Best PSNR: %.2f" % (epoch, avg_psnr, best_psnr))

    # 保存最优权重
    if avg_psnr > best_psnr:
        best_psnr = avg_psnr
        torch.save(generator.state_dict(), "checkpoints/DHAGAN/%s/generator_best.pth" % dataset_name)
        torch.save(discriminator.state_dict(), "checkpoints/DHAGAN/%s/discriminator_best.pth" % dataset_name)
        log(">>> Saved best model (PSNR: %.2f, epoch: %d)" % (best_psnr, epoch))

    ## Save model checkpoints
    if (epoch % ckpt_interval == 0):
        torch.save(generator.state_dict(), "checkpoints/DHAGAN/%s/generator_%d.pth" % (dataset_name, epoch))
        torch.save(discriminator.state_dict(), "checkpoints/DHAGAN/%s/discriminator_%d.pth" % (dataset_name, epoch))
