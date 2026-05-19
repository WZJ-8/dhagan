import torch
import torch.nn as nn
import math

from torch import Tensor

"""
SE 模块(Squeeze-and-Excitation)
"""
class SENet(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(SENet, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.fc(y)
        return x * y


"""
CBAM 模块 (2018 CVPR CBAM: Convolutional Block Attention Module)
http://openaccess.thecvf.com/content_ECCV_2018/papers/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.pdf
串行方式(空间+通道)
"""
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x)) # 全局维度
        max_out = self.fc(self.max_pool(x)) # 重要性维度
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        x_out = self.conv1(x_cat)
        return self.sigmoid(x_out)

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, spatial_kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(spatial_kernel_size)

    def forward(self, x):
        out = x * self.ca(x) # 通道注意力加权
        out = out * self.sa(out) # 空间注意力加权
        return out

# ECA-Net
"""
ECA-Net 模块 (Efficient Channel Attention)(AVPR 2020)
无降维、1D卷积、轻量级通道注意力
"""
class ECANet(nn.Module):
    def __init__(self, in_channels, gamma=2, beta=1):
        super(ECANet, self).__init__()
        # 自适应计算卷积核大小
        t = int(abs((math.log(in_channels, 2) + beta) / gamma))
        kernel_size = t if t % 2 else t + 1
        # 1D 卷积实现跨通道交互(无降维)
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False
        )

        #全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x:Tensor) -> Tensor:
        b, c, h, w = x.shape
        # Squeeze 全局平均池化[b, c, h, w]->[b, c, 1, 1]
        y = self.avg_pool(x)

        # ECA操作跨通道交互
        # [b, c, 1, 1] -> [b, 1, c] -> 1D 卷积 -> [b, 1, c]->[b, c, 1, 1]
        y = y.view(b, 1, c) # 转换为1D卷积格式
        y = self.conv(y) # 跨通道交互
        y = y.view(b, c, 1, 1) # 恢复形状

        # Sigmoid激活生成权重
        y = torch.sigmoid(y)

        # 特征重标定
        return x * y.expand_as(x)

# CA-Net
"""
CA-Net (Coordinate Attention) 坐标注意力(CVPR 2021)
融合通道 + 位置信息，比 SE、CBAM 更轻更强
"""
class CANet(nn.Module):
    def __init__(self, in_channels, reduction_ratio=32):
        super(CANet, self).__init__()
        self.reduction_ratio = reduction_ratio
        mid_channels = max(8, in_channels // reduction_ratio) # 确保

        # 水平（X轴）和垂直（Y轴）方向的池化
        self.x_avg_pool = nn.AdaptiveAvgPool2d((None, 1))
        self.y_avg_pool = nn.AdaptiveAvgPool2d((1, None))

        # 共享权重的两层MLP
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mid_channels, momentum=0.8) # bn
        self.conv2 = nn.Conv2d(mid_channels, in_channels, kernel_size=1)

        # 激活函数
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.shape

        # 1.坐标信息嵌入(Coordinate Information Embedding)
        # X轴方向池化 [b, c, h, w] -> [b, c, h, 1]
        x_avg = self.x_avg_pool(x)

        # Y轴方向池化 [b, c, h, w] -> [b, c, 1, w]
        y_avg = self.y_avg_pool(x)

        # 2.调整y_avg 形状，使其能与x_avg在dim=2拼接
        y_avg = y_avg.permute(0, 1, 3, 2) # [b, c, 1, w] -> [b, c, w, 1]

        # 3.拼接两个方向池化结果 [b, c, h, 1] + [b, c, w, 1] -> [b, c, h+w, 1]
        concat = torch.cat([x_avg, y_avg], dim=2)

        # 4.共享MLP处理
        out = self.relu(self.bn1(self.conv1(concat)))
        out = self.sigmoid(self.conv2(out))

        # 5.分离X/Y轴注意力权重
        x_att, y_att = torch.split(out, [h, w], dim=2) # 拆分为[b, c, h, 1]
        y_att = y_att.permute(0, 1, 3, 2) # [b, c, w, 1] -> [b, c, 1, w]

        # 6.特征图重标定
        return x * x_att.expand_as(x) * y_att.expand_as(x)


"""
CSCANet(Channel-Spatial Coordinate Attention)
"""
class CSCANet(nn.Module):
    def __init__(self, in_channels):
        super(CSCANet, self).__init__()
        self.eca = ECANet(in_channels)
        self.ca = CANet(in_channels)

    def forward(self, x):
        x = self.eca(x)
        x = self.ca(x)
        return x


"""
CSCAM(Channel-Spatial Coordinate Attention with Parallel Fusion)
并联 ECA + CA，通过 1x1 卷积自适应融合
"""
class CSCAM(nn.Module):
    def __init__(self, in_channels, reduction_ratio=32):
        super(CSCAM, self).__init__()
        # 并联两路注意力
        self.eca = ECANet(in_channels)
        self.ca = CANet(in_channels, reduction_ratio)
        # 自适应融合: concat → 1x1 conv → sigmoid → 门控
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels, momentum=0.8),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # 两路独立提取注意力权重
        eca_out = self.eca(x)   # [B, C, H, W]
        ca_out = self.ca(x)     # [B, C, H, W]
        # 拼接 → 融合门控
        concat = torch.cat([eca_out, ca_out], dim=1)  # [B, 2C, H, W]
        gate = self.fusion(concat)                     # [B, C, H, W]
        # 门控加权融合 + 残差
        out = gate * eca_out + (1 - gate) * ca_out
        return out + x


