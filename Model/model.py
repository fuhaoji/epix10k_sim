import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x):
        return self.conv(self.pool(x))

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + out_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        diffY = skip.size(2) - x.size(2)
        diffX = skip.size(3) - x.size(3)
        if diffY != 0 or diffX != 0:
            x = nn.functional.pad(x, [diffX // 2, diffX - diffX // 2,
                                       diffY // 2, diffY - diffY // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    """
    4-level U-Net for EdepMap -> EntryMap regression (electron counting).
    Input/Output: (B, 1, 384, 352)
    """
    def __init__(self, base_ch=32, out_activation="softplus"):
        super().__init__()
        self.in_conv = DoubleConv(1, base_ch)          # 384x352
        self.down1 = Down(base_ch, base_ch * 2)         # 192x176
        self.down2 = Down(base_ch * 2, base_ch * 4)      # 96x88
        self.down3 = Down(base_ch * 4, base_ch * 8)      # 48x44
        self.down4 = Down(base_ch * 8, base_ch * 16)     # 24x22

        self.up1 = Up(base_ch * 16, base_ch * 8)
        self.up2 = Up(base_ch * 8, base_ch * 4)
        self.up3 = Up(base_ch * 4, base_ch * 2)
        self.up4 = Up(base_ch * 2, base_ch)

        self.out_conv = nn.Conv2d(base_ch, 1, kernel_size=1)
        self.out_activation = out_activation

    def forward(self, x):
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        x = self.out_conv(x)
        if self.out_activation == "softplus":
            # electron counts are non-negative -> softplus keeps output >= 0
            # and is smoother than ReLU for gradient flow near zero
            x = nn.functional.softplus(x)
        return x