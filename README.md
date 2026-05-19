# DHA-GAN: Degradation-awared Hybrid Attention GAN for Underwater Image Enhancement

基于生成对抗网络的水下图像增强方法，针对水下场景中的色偏、低对比度、模糊等问题进行端到端修复。

## Network Architecture

DHA-GAN 采用 UNet 编码器-解码器结构，在编码器和瓶颈层分别引入注意力机制：

```
Input (256x256x3)
    │
    ▼
┌─────────────────────────────────────────────┐
│  Encoder (UNetDown + CSCANet)               │
│  ┌─────────────────────────────────────┐    │
│  │ down1: 3→32   + CSCANet (ECA+CA)    │    │
│  │ down2: 32→128 + CSCANet (ECA+CA)    │    │
│  │ down3: 128→256 + CSCANet (ECA+CA)   │    │
│  │ down4: 256→256 + CSCANet (ECA+CA)   │    │
│  │ down5: 256→256                      │    │
│  └─────────────────────────────────────┘    │
│                    │                        │
│                    ▼                        │
│  ┌─────────────────────────────────────┐    │
│  │ Bottleneck: MTFA                    │    │
│  │ 3x3 + 5x5 + 7x7 parallel conv       │    │
│  │ → 1x1 fusion → ECA → residual       │    │
│  └─────────────────────────────────────┘    │
│                    │                        │
│                    ▼                        │
│  Decoder (UNetUp + skip connections)        │
│  ┌─────────────────────────────────────┐    │
│  │ up1: 256→256 + skip(d4)             │    │
│  │ up2: 512→256 + skip(d3)             │    │
│  │ up3: 512→128 + skip(d2)             │    │
│  │ up4: 256→32  + skip(d1)             │    │
│  └─────────────────────────────────────┘    │
│                    │                        │
│                    ▼                        │
│  Output: Upsample → Conv → Tanh             │
└─────────────────────────────────────────────┘
```

## Project Structure

```
DHA-GAN/
├── nets/
│   ├── dhagan.py              # DHA-GAN generator + discriminator
│   └── commons.py             # Shared modules (UNetDown/Up, VGG loss, etc.)
├── utils/
│   ├── attention_modules.py   # SE, CBAM, ECA, CA, CSCANet, CSCAM
│   └── data_utils.py          # Dataset loaders
├── Evaluation/
│   ├── imqual_utils.py        # PSNR / SSIM
│   └── uqim_utils.py          # UIQM / UCIQE
├── configs/                   # Training config files (YAML)
├── train_dhagan.py            # Training script
└── test_evaluate.py           # Test + evaluation (PSNR/SSIM/UIQM/UCIQE)
```

## Supported Datasets

| Dataset | Config | Structure |
|---------|--------|-----------|
| EUVP-200 | `configs/train_euvp200.yaml` | `raw-1985/`, `ref-1985/` |
| UIEB-100 | `configs/train_uieb100.yaml` | `raw-790/`, `ref-790/` |

## Usage

### Training

```bash
python train_dhagan.py --cfg_file configs/train_euvp200.yaml
```

### Testing & Evaluation

```bash
python test_evaluate.py \
    --data_dir path/to/test_images \
    --gt_dir path/to/ground_truth \
    --model_name dhagan \
    --model_path checkpoints/DHAGAN/generator_best.pth
```

Metrics: PSNR, SSIM, UIQM, UCIQE

## Environment

| Item | Version |
|------|---------|
| GPU | NVIDIA GeForce RTX 3050 |
| Python | 3.10 |
| PyTorch | 2.9.1 |
| CUDA | 12.6 |
