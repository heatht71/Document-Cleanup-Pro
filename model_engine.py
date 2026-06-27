import torch
import torch.nn as nn
import cv2
import numpy as np

# ===============================
# DOUBLE CONV BLOCK
# ===============================
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# ===============================
# U-NET MODEL (Grayscale)
# ===============================
class DocumentCleanupPro(nn.Module):
    def __init__(self):
        super().__init__()

        self.down1 = DoubleConv(1, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.down2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.down3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.bottle = DoubleConv(256, 512)

        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv1 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv2 = DoubleConv(256, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv3 = DoubleConv(128, 64)

        self.final = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        d1 = self.down1(x)
        p1 = self.pool1(d1)

        d2 = self.down2(p1)
        p2 = self.pool2(d2)

        d3 = self.down3(p2)
        p3 = self.pool3(d3)

        b = self.bottle(p3)

        u1 = self.up1(b)
        u1 = torch.cat([u1, d3], dim=1)
        u1 = self.conv1(u1)

        u2 = self.up2(u1)
        u2 = torch.cat([u2, d2], dim=1)
        u2 = self.conv2(u2)

        u3 = self.up3(u2)
        u3 = torch.cat([u3, d1], dim=1)
        u3 = self.conv3(u3)

        return torch.sigmoid(self.final(u3))

    # ✅ NOW IT IS A CLASS METHOD
    def denoise_image(self, input_path, output_path, device, img_size=256):
        """
        Flask-compatible inference wrapper
        """

        self.eval()

        img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Invalid image file")

        img = cv2.resize(img, (img_size, img_size))
        img = img.astype("float32") / 255.0

        inp = torch.from_numpy(img)\
            .unsqueeze(0).unsqueeze(0)\
            .to(device)

        with torch.no_grad():
            out = self(inp)

        out_img = out.squeeze().cpu().numpy()
        out_img = (out_img * 255).astype("uint8")

        cv2.imwrite(output_path, out_img)

        return inp, out
