"""
 > Test + Evaluate script for DHA-GAN / FUnIE-GAN / UGAN
   - 测试：输入水下图片 → 生成增强图片
   - 评估：有 ground truth 时计算 PSNR / SSIM / UIQM / UCIQE
"""
# py libs
import os
import sys
import time
import argparse
import numpy as np
from PIL import Image
from glob import glob
from ntpath import basename
from os.path import join, exists

# pytorch libs
import torch
import torch.nn as nn
from torch.autograd import Variable
from torchvision.utils import save_image
import torchvision.transforms as transforms

# evaluation libs
sys.path.insert(0, "Evaluation")
from Evaluation.imqual_utils import getSSIM, getPSNR
from Evaluation.uqim_utils import getUIQM, getUCIQE


## ==========================================
## 模型注册表
## ==========================================
# 添加新模型只需在此处加一行
#   net: 网络架构名称（对应 _ARCH_REGISTRY）
#   input_range: "0_1" 或 "-1_1"
#   weight_key: 权重文件中的 key，None 表示直接加载
MODEL_REGISTRY = {
    "dhagan":    {"net": "dhagan",    "input_range": "-1_1", "weight_key": None},
    "funiegan":  {"net": "funiegan",  "input_range": "-1_1", "weight_key": None},
    "haamgan":   {"net": "haamgan",   "input_range": "-1_1", "weight_key": None},
    "waternet":  {"net": "waternet",  "input_range": "0_1",  "weight_key": "state_dict"},
    "uwcnn":     {"net": "uwcnn",     "input_range": "-1_1", "weight_key": "state_dict"},
    "ugan":      {"net": "ugan",      "input_range": "-1_1", "weight_key": None},
}

# 模型架构注册表：net 名称 → (module_path, class_name, 构造参数)
_ARCH_REGISTRY = {
    "funiegan":  ("nets.funiegan",   "GeneratorFunieGAN", {}),
    "dhagan":    ("nets.dhagan",     "GeneratorDHAGAN",   {}),
    "haamgan":   ("nets.HAAMGAN",    "GeneratorHAAM",     {}),
    "waternet":  ("nets.waternet",   "WaterNet",           {}),
    "uwcnn":     ("nets.uwcnn",     "UWCNN",              {}),
    "ugan":      ("nets.ugan",       "UGAN_Nets",          {"base_model": "pix2pix"}),
}

## ==========================================
## 命令行参数
## ==========================================
parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", type=str, default="../dataset/UIEB-100/raw-100",
                    help="待测试的水下图片文件夹")
parser.add_argument("--gt_dir", type=str, default="../dataset/UIEB-100/ref-100",
                    help="ground truth 文件夹（留空则只测试不评估）")
# parser.add_argument("--data_dir", type=str, default="../dataset/EUVP-200/EUVP-200/raw-200",
#                     help="待测试的水下图片文件夹")
# parser.add_argument("--gt_dir", type=str, default="../dataset/EUVP-200/EUVP-200/ref-200",
                    # help="ground truth 文件夹（留空则只测试不评估）")
parser.add_argument("--sample_dir", type=str, default="data/output/",
                    help="增强结果保存文件夹")
parser.add_argument("--model_name", type=str, default="dhagan",
                    help="模型名称: " + " / ".join(MODEL_REGISTRY.keys()))
# parser.add_argument("--model_path", type=str, default="checkpoints/DHAGAN/EUVP-200/generator_best.pth",
                    # help="模型权重路径 (.pth)")
parser.add_argument("--model_path", type=str, default="checkpoints/DHAGAN/uw_data/generator_best.pth",
                    help="模型权重路径 (.pth)")
# parser.add_argument("--model_path", type=str, default="checkpoints/DHAGAN/UIEB-100/generator_best.pth",
#                     help="模型权重路径 (.pth)")
opt = parser.parse_args()


## ==========================================
## 模型加载（统一逻辑）
## ==========================================
assert exists(opt.model_path), "model not found: %s" % opt.model_path
os.makedirs(opt.sample_dir, exist_ok=True)
is_cuda = torch.cuda.is_available()
Tensor = torch.cuda.FloatTensor if is_cuda else torch.FloatTensor

model_key = opt.model_name.lower()
if model_key not in MODEL_REGISTRY:
    raise ValueError("Unknown model_name: %s (available: %s)" % (model_key, list(MODEL_REGISTRY.keys())))

reg = MODEL_REGISTRY[model_key]
net_name = reg["net"]

# 动态导入模型架构
if net_name not in _ARCH_REGISTRY:
    raise ValueError("Unknown net: %s (add it to _ARCH_REGISTRY)" % net_name)
module_path, class_name, ctor_args = _ARCH_REGISTRY[net_name]
import importlib
mod = importlib.import_module(module_path)
model_cls = getattr(mod, class_name)
if net_name == "ugan":
    model = model_cls(**ctor_args).netG
else:
    model = model_cls(**ctor_args)

# 加载权重
ckpt = torch.load(opt.model_path, map_location='cpu')
weight_key = reg.get("weight_key")
if weight_key and weight_key in ckpt:
    model.load_state_dict(ckpt[weight_key])
else:
    model.load_state_dict(ckpt)
if is_cuda:
    model.cuda()
model.eval()
print("Loaded model from %s" % opt.model_path)


## ==========================================
## 数据预处理（统一逻辑）
## ==========================================
img_width, img_height = 256, 256
input_range = reg["input_range"]
if input_range == "0_1":
    transform = transforms.Compose([
        transforms.Resize((img_height, img_width), Image.BICUBIC),
        transforms.ToTensor(),
    ])
else:
    transform = transforms.Compose([
        transforms.Resize((img_height, img_width), Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


## ==========================================
## 测试阶段：生成增强图片
## ==========================================
test_files = sorted(glob(join(opt.data_dir, "*.*")))
assert len(test_files) > 0, "No images found in %s" % opt.data_dir
times = []
print("\n>>> Testing on %d images..." % len(test_files))

for path in test_files:
    inp_img = transform(Image.open(path))
    inp_img = Variable(inp_img).type(Tensor).unsqueeze(0)

    if is_cuda:
        torch.cuda.synchronize()
    s = time.time()
    gen_img = model(inp_img)
    if is_cuda:
        torch.cuda.synchronize()
    times.append(time.time() - s)

    # 只保存增强图
    save_image(gen_img.data, join(opt.sample_dir, basename(path)), normalize=(input_range != "0_1"))
    print("  Tested: %s" % basename(path))

# 运行时间统计
if len(times) > 1:
    Ttime = np.sum(times[1:])
    Mtime = np.mean(times[1:])
    print("\n>>> Runtime: %d sec total, %.3f fps (avg)" % (Ttime, 1. / Mtime))
print(">>> Enhanced images saved to: %s" % opt.sample_dir)


## ==========================================
## 评估阶段：计算 PSNR / SSIM / UIQM
## ==========================================
if opt.gt_dir and exists(opt.gt_dir):
    print("\n>>> Evaluating metrics...")

    gt_files = sorted(glob(join(opt.gt_dir, "*.*")))
    gen_files = sorted(glob(join(opt.sample_dir, "*.*")))
    assert len(gt_files) > 0, "No ground truth images found in %s" % opt.gt_dir

    ssims, psnrs, uiqms, uciqes = [], [], [], []

    # 建立 basename → path 的映射，按文件名匹配
    gt_map = {basename(p).split('.')[0]: p for p in gt_files}

    for gen_path in gen_files:
        fname = basename(gen_path).split('.')[0]
        if fname not in gt_map:
            continue

        gt_path = gt_map[fname]
        gt_img = Image.open(gt_path).convert("RGB").resize((img_width, img_height))
        # 兼容拼接图和单独增强图
        gen_raw = Image.open(gen_path).convert("RGB")
        if gen_raw.width > img_width:
            gen_img = gen_raw.resize((img_width * 2, img_height)).crop((img_width, 0, img_width * 2, img_height))
        else:
            gen_img = gen_raw.resize((img_width, img_height))

        gen_np = np.array(gen_img)

        # SSIM (RGB)
        ssim = getSSIM(np.array(gt_img), gen_np)
        ssims.append(ssim)

        # PSNR (灰度图)
        psnr = getPSNR(np.array(gt_img.convert("L")),
                        np.array(gen_img.convert("L")))
        psnrs.append(psnr)

        # UIQM (无需 GT，对增强图计算)
        uiqm = getUIQM(gen_np)
        uiqms.append(uiqm)

        # UCIQE (无需 GT，对增强图计算)
        uciqe = getUCIQE(gen_np)
        uciqes.append(uciqe)

    ssims = np.array(ssims)
    psnrs = np.array(psnrs)
    uiqms = np.array(uiqms)
    uciqes = np.array(uciqes)

    print("\n" + "=" * 50)
    print("  Model: %s" % opt.model_name)
    print("  Samples: %d" % len(ssims))
    print("-" * 50)
    print("  PSNR:  %.2f +/- %.2f" % (np.mean(psnrs), np.std(psnrs)))
    print("  SSIM:  %.4f +/- %.4f" % (np.mean(ssims), np.std(ssims)))
    print("  UIQM:  %.4f +/- %.4f" % (np.mean(uiqms), np.std(uiqms)))
    print("  UCIQE: %.4f +/- %.4f" % (np.mean(uciqes), np.std(uciqes)))
    print("=" * 50)
else:
    print("\n>>> No gt_dir provided, skipping evaluation.")
    print(">>> (Provide --gt_dir to compute PSNR/SSIM/UIQM/UCIQE)")
