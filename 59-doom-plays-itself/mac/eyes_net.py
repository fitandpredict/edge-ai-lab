"""The eye: 128x64 picture in, 512 numbers out. Same shape as the stand-in nets timed on the board, so its cost is known."""
import torch
from torch import nn
import torch.nn.functional as F


class Same(nn.Conv2d):                       # ESP-NN pads a stride-2 layer on the right and bottom only
    def forward(self, x): return super().forward(F.pad(x, (0, 1, 0, 1)))


def step(conv, c): return nn.Sequential(conv, nn.BatchNorm2d(c, momentum=0.05), nn.ReLU())


class Eye(nn.Module):
    def __init__(self, width=16, out=16):
        super().__init__(); c = width; layers = [step(Same(1, c, 3, 2, bias=False), c)]
        for _ in range(3):
            layers += [step(Same(c, c, 3, 2, groups=c, bias=False), c), step(nn.Conv2d(c, 2 * c, 1, bias=False), 2 * c)]; c *= 2
        layers += [step(nn.Conv2d(c, out, 1, bias=False), out)]
        self.layers = nn.Sequential(*layers); self.features = out * 32

    def forward(self, x): return self.layers(x).flatten(1)
