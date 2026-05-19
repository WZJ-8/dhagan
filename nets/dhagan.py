"""
DHA-GAN 网络架构
Encoder: CSCANet (ECA+CA)
Bottleneck: MTFA (3x3+5x5+7x7 + ECA + residual)
Decoder: UNetUp + skip connections
"""
import torch
import torch.nn as nn
from utils.attention_modules import CSCANet, ECANet


class UNetDown(nn.Module):
    def __init__(self, in_size, out_size, bn=True):
        super(UNetDown, self).__init__()
        layers = [nn.Conv2d(in_size, out_size, 4, 2, 1, bias=False)]
        if bn: layers.append(nn.BatchNorm2d(out_size, momentum=0.8))
        layers.append(nn.LeakyReLU(0.2))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class UNetUp(nn.Module):
    def __init__(self, in_size, out_size):
        super(UNetUp, self).__init__()
        layers = [
            nn.ConvTranspose2d(in_size, out_size, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_size, momentum=0.8),
            nn.ReLU(inplace=True),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x, skip_input):
        x = self.model(x)
        x = torch.cat((x, skip_input), 1)
        return x


class MTFA(nn.Module):
    """MTFA: Multi-scale Triple Feature Aggregation
       3x3 + 5x5 + 7x7 parallel convolutions + 1x1 fusion + ECA + residual
    """
    def __init__(self, in_channels):
        super(MTFA, self).__init__()
        self.conv_3x3 = nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=True)
        self.conv_5x5 = nn.Conv2d(in_channels, in_channels, 5, padding=2, bias=True)
        self.conv_7x7 = nn.Conv2d(in_channels, in_channels, 7, padding=3, bias=True)
        self.fusion = nn.Conv2d(in_channels * 3, in_channels, 1, bias=True)
        self.eca = ECANet(in_channels)
        self.gelu = nn.GELU()

    def forward(self, x):
        out_3 = self.gelu(self.conv_3x3(x))
        out_5 = self.gelu(self.conv_5x5(x))
        out_7 = self.gelu(self.conv_7x7(x))
        concat = torch.cat([out_3, out_5, out_7], 1)
        out = self.gelu(self.fusion(concat))
        out = self.eca(out)
        return out + x  # residual connection


class GeneratorDHAGAN(nn.Module):

    def __init__(self, in_channels=3, out_channels=3):
        super(GeneratorDHAGAN, self).__init__()
        # Encoder: CSCANet (ECA + Coordinate Attention)
        self.down1 = UNetDown(in_channels, 32, bn=False)
        self.csca1 = CSCANet(32)
        self.down2 = UNetDown(32, 128)
        self.csca2 = CSCANet(128)
        self.down3 = UNetDown(128, 256)
        self.csca3 = CSCANet(256)
        self.down4 = UNetDown(256, 256)
        self.csca4 = CSCANet(256)
        self.down5 = UNetDown(256, 256, bn=False)
        # Bottleneck: MTFA (multi-scale triple feature aggregation)
        self.mtfa = MTFA(256)
        # Decoder: UNetUp + skip connections
        self.up1 = UNetUp(256, 256)
        self.up2 = UNetUp(512, 256)
        self.up3 = UNetUp(512, 128)
        self.up4 = UNetUp(256, 32)
        # Output
        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(64, out_channels, 4, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        # Encoder
        d1 = self.down1(x);  d1 = self.csca1(d1)
        d2 = self.down2(d1); d2 = self.csca2(d2)
        d3 = self.down3(d2); d3 = self.csca3(d3)
        d4 = self.down4(d3); d4 = self.csca4(d4)
        d5 = self.down5(d4)
        # Bottleneck
        d5 = self.mtfa(d5)
        # Decoder
        u1 = self.up1(d5, d4)
        u2 = self.up2(u1, d3)
        u3 = self.up3(u2, d2)
        u4 = self.up4(u3, d1)
        img = self.final(u4)
        return img


class DiscriminatorDHAGAN(nn.Module):
    def __init__(self, in_channels=3):
        super(DiscriminatorDHAGAN, self).__init__()
        def discriminator_block(in_filters, out_filters, bn=True):
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]
            if bn: layers.append(nn.BatchNorm2d(out_filters, momentum=0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        self.model = nn.Sequential(
            *discriminator_block(in_channels*2, 32, bn=False),
            *discriminator_block(32, 64),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(256, 1, 4, padding=1, bias=False)
        )

    def forward(self, img_A, img_B):
        img_input = torch.cat((img_A, img_B), 1)
        return self.model(img_input)
