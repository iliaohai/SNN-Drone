import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class SNNConvBlock(nn.Module):
    """SNN 脉冲卷积模块（替换原 Conv）"""
    def __init__(self, in_channels, out_channels, kernel_size, stride, beta=0.5, threshold=1.0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=kernel_size//2)
        self.lif = snn.Leaky(beta=beta, threshold=threshold, spike_grad=surrogate.fast_sigmoid())
        self.membrane = None  # 膜电位状态

    def forward(self, x):
        if self.membrane is None:
            self.membrane = self.lif.init_leaky()  # 初始化膜电位
        x = self.conv(x)
        spike, self.membrane = self.lif(x, self.membrane)
        return spike

class C3k2_SNN(nn.Module):
    """修改后的 C3k2 模块（内部卷积替换为 SNNConvBlock）"""
    def __init__(self, c1, c2, shortcut=False, g=0.25):
        super().__init__()
        c_ = int(c2 * g)
        self.cv1 = SNNConvBlock(c1, c_, 1, 1)  # 脉冲卷积
        self.cv2 = SNNConvBlock(c1, c_, 1, 1)
        self.cv3 = SNNConvBlock(2*c_, c2, 1, 1)
        self.m = nn.Sequential(*[SNNConvBlock(c_, c_, 3, 1) for _ in range(2)])

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

class A2C2f_SNN(nn.Module):
    """修改后的 A2C2f 模块（内部卷积替换为 SNNConvBlock）"""
    def __init__(self, c1, c2, shortcut=True, g=1):
        super().__init__()
        c_ = int(c2 * g)
        self.cv1 = SNNConvBlock(c1, c_, 1, 1)
        self.cv2 = SNNConvBlock(c1, c_, 1, 1)
        self.cv3 = SNNConvBlock(2*c_, c2, 1, 1)
        self.m = nn.Sequential(*[SNNConvBlock(c_, c_, 3, 1) for _ in range(4)])

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))