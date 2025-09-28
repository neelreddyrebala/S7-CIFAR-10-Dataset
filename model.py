import torch
import torch.nn as nn

# ---- Small helper blocks ----
class DepthwiseSeparableConv(nn.Module):
    """
    DW 3x3 (groups=in_ch) + PW 1x1 to out_ch
    """
    def __init__(self, in_ch, out_ch, k=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=k, padding=padding, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Net(nn.Module):
    """
    C1-C2-C3-C4-O (no MaxPool)
    - C1: 3x3, 3x3  (3->24->24)
    - C2: DepthwiseSeparable (24->48) + 3x3 (48->48)
    - C3: Dilated 3x3 d=2 (48->64), d=4 (64->64), d=8 (64->64)
    - C4: 3x3 stride=2 (64->96), 1x1 (96->64), depthwise 3x3, depthwise 3x3
    - GAP -> FC(64->10)
    RF ~ 47; Params < 200k
    """
    def __init__(self, num_classes=10, dropout=0.0):
        super().__init__()
        self.num_classes = num_classes

        # C1
        self.c1 = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )

        # C2: depthwise-separable + regular conv
        self.c2 = nn.Sequential(
            DepthwiseSeparableConv(24, 48, k=3, padding=1),  # DW+PW (counts as DS conv)
            nn.Conv2d(48, 48, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        # C3: dilated stack for RF growth
        self.c3 = nn.Sequential(
            nn.Conv2d(48, 64, 3, stride=1, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, 3, stride=1, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, 3, stride=1, padding=8, dilation=8, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # C4: last conv stride=2 (downsample once), then light RF boosters
        self.c4 = nn.Sequential(
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),   # last conv has stride=2
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),

            nn.Conv2d(96, 64, 1, bias=False),                        # compress channels
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # two pure depthwise 3x3 to cheaply add RF (no channel mixing here)
            nn.Conv2d(64, 64, 3, stride=1, padding=1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, 3, stride=1, padding=1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc  = nn.Linear(64, num_classes)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.c1(x)
        x = self.c2(x)
        x = self.c3(x)
        x = self.c4(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ---------- Utilities for summary & RF ----------
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_receptive_field(model: nn.Module):
    """
    Approximate RF for Conv2d layers in forward order.
    Assumes NCHW input, starts with r=1, j=1; only Conv2d layers affect RF.
    """
    r, j = 1, 1
    details = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            k = m.kernel_size[0]
            s = m.stride[0]
            d = m.dilation[0]
            k_eff = k + (k - 1) * (d - 1)
            r = r + (k_eff - 1) * j
            j = j * s
            details.append((k, s, d, k_eff, r, j))
    return r, j, details


if __name__ == "__main__":
    # quick local test
    net = Net()
    params = count_parameters(net)
    rf, jump, _ = compute_receptive_field(net)
    print(f"Params: {params}, RF: {rf}, final jump: {jump}")
