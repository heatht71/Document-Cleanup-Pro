import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
# Note: You will need to install this: pip install pytorch-msssim
from pytorch_msssim import ssim 

from model_engine import DocumentCleanupPro

# ===============================
# DEVICE & HYPERPARAMETERS
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LEARNING_RATE = 0.0002
EPOCHS = 200  # Increased for better convergence

# ===============================
# ENHANCED NOISE SIMULATION
# ===============================
def add_document_noise(img):
    """
    Simulates real-world document degradation: 
    Gaussian noise, Salt & Pepper, and light blurring.
    """
    # 1. Gaussian Noise (Grain)
    noise = torch.randn_like(img) * random.uniform(0.05, 0.12)
    img = img + noise

    # 2. Stronger Salt and Pepper (Digital artifacts)
    prob = random.uniform(0.01, 0.03)
    mask = torch.rand_like(img)
    img[mask < prob] = 0.0  # Pepper
    img[mask > 1 - prob] = 1.0  # Salt

    # 3. Random Brightness/Contrast shifts
    img = img * random.uniform(0.8, 1.2)
    
    return torch.clamp(img, 0., 1.)

# ===============================
# TRAINING DATASET SETUP
# ===============================
# Updated to Grayscale to prevent "Rainbow" noise
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1), 
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

def train():
    # Ensure your model architecture in model_engine.py is 
    # updated to (in_channels=1, out_channels=1)
    model = DocumentCleanupPro().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Pixel-wise loss
    l1_criterion = nn.L1Loss() 

    dataset_path = "train_data/clean"
    if not os.path.exists(dataset_path):
        print(f"Error: Path {dataset_path} not found.")
        return
        
    images = [f for f in os.listdir(dataset_path) if f.endswith(('.png', '.jpg', '.jpeg'))]

    print(f"🚀 Training for 35dB Quality (SSIM Focus)...")

    for epoch in range(EPOCHS):
        total_loss = 0
        random.shuffle(images)

        for img_name in images:
            img_path = os.path.join(dataset_path, img_name)
            img = Image.open(img_path).convert("L") # Load as Grayscale

            clean = transform(img).unsqueeze(0).to(device)
            noisy = add_document_noise(clean)

            output = model(noisy)

            # COMBINED LOSS: 20% Pixel Intensity + 80% Structural Similarity
            # This is the secret to reaching 0.94 SSIM
            pixel_loss = l1_criterion(output, clean)
            structural_loss = 1 - ssim(output, clean, data_range=1.0, size_average=True)
            
            loss = (0.2 * pixel_loss) + (0.8 * structural_loss)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(images)
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

        # Save weights every 50 epochs
        if (epoch + 1) % 50 == 0:
            torch.save(model.state_dict(), f"weights_epoch_{epoch+1}.pth")

    torch.save(model.state_dict(), "weights.pth")
    print("✅ weights.pth saved with high-fidelity settings!")

if __name__ == "__main__":
    train()
