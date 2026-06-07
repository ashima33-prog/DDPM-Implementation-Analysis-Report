# part_b/ddpm_conditional.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

class ConditionalConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim=128, label_emb_dim=32, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.norm2 = nn.BatchNorm2d(out_channels)
        
        # Time embedding projection
        self.time_proj = nn.Linear(time_emb_dim, out_channels)
        
        # Label embedding
        self.label_emb = nn.Embedding(num_classes, label_emb_dim)
        self.label_proj = nn.Linear(label_emb_dim, out_channels)
        
    def forward(self, x, time_emb, labels):
        # First convolution
        h = F.relu(self.norm1(self.conv1(x)))
        
        # Add time embedding
        time_proj = self.time_proj(time_emb)[:, :, None, None]
        h = h + time_proj
        
        # Add label embedding
        label_emb = self.label_emb(labels)
        label_proj = self.label_proj(label_emb)[:, :, None, None]
        h = h + label_proj
        
        # Second convolution
        h = F.relu(self.norm2(self.conv2(h)))
        return h

class ConditionalUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, time_emb_dim=128, label_emb_dim=32, num_classes=10):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.label_emb_dim = label_emb_dim
        self.num_classes = num_classes
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_emb_dim // 2),
            nn.ReLU(),
            nn.Linear(time_emb_dim // 2, time_emb_dim),
        )
        
        # Encoder (downsampling) with conditioning
        self.enc1 = ConditionalConvBlock(in_channels, 64, time_emb_dim, label_emb_dim, num_classes)
        self.enc2 = ConditionalConvBlock(64, 128, time_emb_dim, label_emb_dim, num_classes)
        
        # Bottleneck with conditioning
        self.bottleneck = ConditionalConvBlock(128, 256, time_emb_dim, label_emb_dim, num_classes)
        
        # Decoder (upsampling) with conditioning
        self.dec2 = ConditionalConvBlock(256 + 128, 128, time_emb_dim, label_emb_dim, num_classes)
        self.dec1 = ConditionalConvBlock(128 + 64, 64, time_emb_dim, label_emb_dim, num_classes)
        
        # Final layer
        self.final = nn.Conv2d(64, out_channels, 1)
        
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
    def forward(self, x, timestep, labels):
        # Time embedding
        t = timestep.float().unsqueeze(-1)
        t_emb = self.time_mlp(t)
        
        # Encoder
        enc1 = self.enc1(x, t_emb, labels)
        enc1_pool = self.pool(enc1)
        
        enc2 = self.enc2(enc1_pool, t_emb, labels)
        enc2_pool = self.pool(enc2)
        
        # Bottleneck
        bottleneck = self.bottleneck(enc2_pool, t_emb, labels)
        
        # Decoder
        dec2 = self.upsample(bottleneck)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2, t_emb, labels)
        
        dec1 = self.upsample(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1, t_emb, labels)
        
        return self.final(dec1)

class ConditionalDDPM:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02, device='cuda'):
        self.timesteps = timesteps
        self.device = device
        
        # Linear schedule for betas
        self.betas = torch.linspace(beta_start, beta_end, timesteps).to(device)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.)
        
        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        
    def q_sample(self, x_start, t, noise=None):
        """Forward diffusion process"""
        if noise is None:
            noise = torch.randn_like(x_start)
            
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_losses(self, denoise_model, x_start, t, labels, noise=None):
        """Calculate training loss with label conditioning"""
        if noise is None:
            noise = torch.randn_like(x_start)
            
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = denoise_model(x_noisy, t, labels)
        
        loss = F.mse_loss(noise, predicted_noise)
        return loss
    
    @torch.no_grad()
    def p_sample(self, model, x, t, t_index, labels):
        """Single denoising step with label conditioning"""
        betas_t = self.betas[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        sqrt_recip_alphas_t = torch.sqrt(1.0 / self.alphas[t])[:, None, None, None]
        
        # Predict noise with label conditioning
        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * model(x, t, labels) / sqrt_one_minus_alphas_cumprod_t
        )
        
        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = self.posterior_variance[t][:, None, None, None]
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    @torch.no_grad()
    def p_sample_loop(self, model, shape, labels):
        """Generate samples by reverse diffusion with label conditioning"""
        device = next(model.parameters()).device
        
        b = shape[0]
        img = torch.randn(shape, device=device)
        imgs = []
        
        for i in tqdm(reversed(range(0, self.timesteps)), desc='sampling loop time step', total=self.timesteps):
            t = torch.full((b,), i, device=device, dtype=torch.long)
            img = self.p_sample(model, img, t, i, labels)
            imgs.append(img.cpu())
        return imgs
    
    @torch.no_grad()
    def sample(self, model, image_size, labels, batch_size=16, channels=1):
        """Generate conditional samples"""
        if isinstance(labels, int):
            labels = torch.full((batch_size,), labels, dtype=torch.long)
        
        labels = labels.to(next(model.parameters()).device)
        return self.p_sample_loop(model, shape=(batch_size, channels, image_size, image_size), labels=labels)

def train_conditional_model():
    # Hyperparameters
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    timesteps = 1000
    batch_size = 128
    epochs = 10
    learning_rate = 1e-3
    image_size = 28
    num_classes = 10
    
    print(f"Using device: {device}")
    
    # Dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # Scale to [-1, 1]
    ])
    
    dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    # Model
    model = ConditionalUNet(in_channels=1, out_channels=1, num_classes=num_classes).to(device)
    ddpm = ConditionalDDPM(timesteps=timesteps, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training
    losses = []
    model.train()
    
    for epoch in range(epochs):
        epoch_losses = []
        pbar = tqdm(dataloader)
        for batch_idx, (data, labels) in enumerate(pbar):
            data = data.to(device)
            labels = labels.to(device)
            
            # Sample random timesteps
            t = torch.randint(0, timesteps, (data.shape[0],), device=device).long()
            
            # Calculate loss with label conditioning
            loss = ddpm.p_losses(model, data, t, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_losses.append(loss.item())
            pbar.set_description(f'Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}')
            
        avg_loss = np.mean(epoch_losses)
        losses.append(avg_loss)
        print(f'Epoch {epoch+1}, Average Loss: {avg_loss:.4f}')
    
    # Save model
    os.makedirs('results', exist_ok=True)
    torch.save(model.state_dict(), 'results/ddpm_conditional.pth')
    
    # Plot training loss
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.title('Conditional DDPM Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig('results/conditional_training_loss.png')
    plt.close()
    
    return model, ddpm, losses

def generate_conditional_samples(model, ddpm, device):
    """Generate samples for different classes"""
    model.eval()
    image_size = 28
    
    # Generate samples for each digit (0-9)
    fig, axes = plt.subplots(3, 10, figsize=(20, 6))
    
    for class_label in range(10):
        print(f"Generating samples for class {class_label}...")
        
        # Generate 3 samples per class
        samples = ddpm.sample(model, image_size=image_size, labels=class_label, 
                             batch_size=3, channels=1)
        final_samples = samples[-1]
        
        for i in range(3):
            ax = axes[i, class_label]
            ax.imshow(final_samples[i].squeeze(), cmap='gray')
            ax.set_title(f'Class {class_label}')
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('results/conditional_samples.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Generate a comparison grid for specific classes
    selected_classes = [0, 1, 7]  # Select 3 different classes for detailed view
    fig, axes = plt.subplots(len(selected_classes), 8, figsize=(16, 6))
    
    for row, class_label in enumerate(selected_classes):
        samples = ddpm.sample(model, image_size=image_size, labels=class_label, 
                             batch_size=8, channels=1)
        final_samples = samples[-1]
        
        for col in range(8):
            ax = axes[row, col]
            ax.imshow(final_samples[col].squeeze(), cmap='gray')
            if col == 0:
                ax.set_ylabel(f'Class {class_label}', fontsize=12)
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('results/detailed_conditional_samples.png', dpi=150, bbox_inches='tight')
    plt.close()

def compare_conditional_vs_unconditional():
    """Compare conditional vs unconditional generation quality"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load both models if they exist
    try:
        # Load unconditional model
        from partA import SimpleUNet, DDPM
        uncond_model = SimpleUNet(in_channels=1, out_channels=1).to(device)
        uncond_model.load_state_dict(torch.load('results/ddpm_unconditional.pth'))
        uncond_ddpm = DDPM(device=device)
        
        # Load conditional model
        cond_model = ConditionalUNet(in_channels=1, out_channels=1).to(device)
        cond_model.load_state_dict(torch.load('results/ddpm_conditional.pth'))
        cond_ddpm = ConditionalDDPM(device=device)
        
        # Generate samples
        uncond_model.eval()
        cond_model.eval()
        
        # Unconditional samples
        uncond_samples = uncond_ddpm.sample(uncond_model, image_size=28, batch_size=8, channels=1)
        uncond_final = uncond_samples[-1]
        
        # Conditional samples for digit 7
        cond_samples = cond_ddpm.sample(cond_model, image_size=28, labels=7, batch_size=8, channels=1)
        cond_final = cond_samples[-1]
        
        # Plot comparison
        fig, axes = plt.subplots(2, 8, figsize=(16, 4))
        
        # Unconditional samples
        for i in range(8):
            axes[0, i].imshow(uncond_final[i].squeeze(), cmap='gray')
            axes[0, i].axis('off')
            if i == 0:
                axes[0, i].set_ylabel('Unconditional', fontsize=12)
        
        # Conditional samples
        for i in range(8):
            axes[1, i].imshow(cond_final[i].squeeze(), cmap='gray')
            axes[1, i].axis('off')
            if i == 0:
                axes[1, i].set_ylabel('Conditional (7)', fontsize=12)
        
        plt.tight_layout()
        plt.savefig('results/conditional_vs_unconditional.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print("Comparison saved!")
        
    except FileNotFoundError:
        print("Model files not found. Please train both models first.")

def classifier_free_guidance_sample(model, ddpm, labels, guidance_scale=3.0, image_size=28, batch_size=4):
    """Implement classifier-free guidance for better conditional generation"""
    device = next(model.parameters()).device
    
    # Unconditional label (use -1 or num_classes as null class)
    null_labels = torch.full_like(labels, -1)
    
    model.eval()
    
    b = batch_size
    img = torch.randn((b, 1, image_size, image_size), device=device)
    
    for i in tqdm(reversed(range(0, ddpm.timesteps)), desc='CFG sampling', total=ddpm.timesteps):
        t = torch.full((b,), i, device=device, dtype=torch.long)
        
        # Predict noise with conditioning
        with torch.no_grad():
            # Conditional prediction
            noise_cond = model(img, t, labels)
            
            # Unconditional prediction (using a special null class)
            # For simplicity, we'll use class 0 as proxy for unconditional
            noise_uncond = model(img, t, torch.zeros_like(labels))
            
            # Classifier-free guidance
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
        
        # Standard DDPM reverse step
        betas_t = ddpm.betas[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = ddpm.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        sqrt_recip_alphas_t = torch.sqrt(1.0 / ddpm.alphas[t])[:, None, None, None]
        
        model_mean = sqrt_recip_alphas_t * (
            img - betas_t * noise_pred / sqrt_one_minus_alphas_cumprod_t
        )
        
        if i == 0:
            img = model_mean
        else:
            posterior_variance_t = ddpm.posterior_variance[t][:, None, None, None]
            noise = torch.randn_like(img)
            img = model_mean + torch.sqrt(posterior_variance_t) * noise
    
    return img

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Train conditional model
    print("Training conditional DDPM...")
    model, ddpm, losses = train_conditional_model()
    
    # Generate conditional samples
    print("Generating conditional samples...")
    generate_conditional_samples(model, ddpm, device)
    
    # Compare with unconditional if available
    print("Comparing conditional vs unconditional...")
    compare_conditional_vs_unconditional()
    
    # Demonstrate classifier-free guidance
    print("Generating samples with classifier-free guidance...")
    labels = torch.tensor([0, 1, 2, 3]).to(device)
    cfg_samples = classifier_free_guidance_sample(model, ddpm, labels, guidance_scale=2.0)
    
    # Save CFG samples
    fig, axes = plt.subplots(1, 4, figsize=(8, 2))
    for i in range(4):
        axes[i].imshow(cfg_samples[i].squeeze().cpu(), cmap='gray')
        axes[i].set_title(f'CFG Class {i}')
        axes[i].axis('off')
    plt.tight_layout()
    plt.savefig('results/cfg_samples.png')
    plt.close()
    
    print("All experiments completed! Check the 'results' folder for outputs.")

if __name__ == "__main__":
    main()