# part_a/ddpm_unconditional.py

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

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim=128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.norm2 = nn.BatchNorm2d(out_channels)
        
        # Time embedding projection
        self.time_proj = nn.Linear(time_emb_dim, out_channels)
        
    def forward(self, x, time_emb):
        # First convolution
        h = F.relu(self.norm1(self.conv1(x)))
        
        # Add time embedding
        time_proj = self.time_proj(time_emb)[:, :, None, None]
        h = h + time_proj
        
        # Second convolution
        h = F.relu(self.norm2(self.conv2(h)))
        return h

class SimpleUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, time_emb_dim=128):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_emb_dim // 2),
            nn.ReLU(),
            nn.Linear(time_emb_dim // 2, time_emb_dim),
        )
        
        # Encoder (downsampling)
        self.enc1 = ConvBlock(in_channels, 64, time_emb_dim)
        self.enc2 = ConvBlock(64, 128, time_emb_dim)
        
        # Bottleneck
        self.bottleneck = ConvBlock(128, 256, time_emb_dim)
        
        # Decoder (upsampling)
        self.dec2 = ConvBlock(256 + 128, 128, time_emb_dim)
        self.dec1 = ConvBlock(128 + 64, 64, time_emb_dim)
        
        # Final layer
        self.final = nn.Conv2d(64, out_channels, 1)
        
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
    def pos_encoding(self, t, channels):
        inv_freq = 1.0 / (10000 ** (torch.arange(0, channels, 2).float() / channels))
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc
        
    def forward(self, x, timestep):
        # Time embedding
        t = timestep.float().unsqueeze(-1)
        t_emb = self.time_mlp(t)
        
        # Encoder
        enc1 = self.enc1(x, t_emb)
        enc1_pool = self.pool(enc1)
        
        enc2 = self.enc2(enc1_pool, t_emb)
        enc2_pool = self.pool(enc2)
        
        # Bottleneck
        bottleneck = self.bottleneck(enc2_pool, t_emb)
        
        # Decoder
        dec2 = self.upsample(bottleneck)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2, t_emb)
        
        dec1 = self.upsample(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1, t_emb)
        
        return self.final(dec1)

class DDPM:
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
    
    def p_losses(self, denoise_model, x_start, t, noise=None):
        """Calculate training loss"""
        if noise is None:
            noise = torch.randn_like(x_start)
            
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = denoise_model(x_noisy, t)
        
        loss = F.mse_loss(noise, predicted_noise)
        return loss
    
    @torch.no_grad()
    def p_sample(self, model, x, t, t_index):
        """Single denoising step"""
        betas_t = self.betas[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        sqrt_recip_alphas_t = torch.sqrt(1.0 / self.alphas[t])[:, None, None, None]
        
        # Predict noise
        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * model(x, t) / sqrt_one_minus_alphas_cumprod_t
        )
        
        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = self.posterior_variance[t][:, None, None, None]
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    @torch.no_grad()
    def p_sample_loop(self, model, shape):
        """Generate samples by reverse diffusion"""
        device = next(model.parameters()).device
        
        b = shape[0]
        img = torch.randn(shape, device=device)
        imgs = []
        
        for i in tqdm(reversed(range(0, self.timesteps)), desc='sampling loop time step', total=self.timesteps):
            t = torch.full((b,), i, device=device, dtype=torch.long)
            img = self.p_sample(model, img, t, i)
            imgs.append(img.cpu())
        return imgs
    
    @torch.no_grad()
    def sample(self, model, image_size, batch_size=16, channels=1):
        """Generate samples"""
        return self.p_sample_loop(model, shape=(batch_size, channels, image_size, image_size))

def train_model():
    # Hyperparameters
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    timesteps = 1000
    batch_size = 128
    epochs = 10
    learning_rate = 1e-3
    image_size = 28
    
    print(f"Using device: {device}")
    
    # Dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # Scale to [-1, 1]
    ])
    
    dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    # Model
    model = SimpleUNet(in_channels=1, out_channels=1).to(device)
    ddpm = DDPM(timesteps=timesteps, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training
    losses = []
    model.train()
    
    for epoch in range(epochs):
        epoch_losses = []
        pbar = tqdm(dataloader)
        for batch_idx, (data, _) in enumerate(pbar):
            data = data.to(device)
            
            # Sample random timesteps
            t = torch.randint(0, timesteps, (data.shape[0],), device=device).long()
            
            # Calculate loss
            loss = ddpm.p_losses(model, data, t)
            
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
    torch.save(model.state_dict(), 'results/ddpm_unconditional.pth')
    
    # Plot training loss
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig('results/training_loss.png')
    plt.close()
    
    # Generate samples
    model.eval()
    samples = ddpm.sample(model, image_size=image_size, batch_size=16, channels=1)
    
    # Save final samples
    final_samples = samples[-1]
    
    # Create a grid of images
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i in range(16):
        ax = axes[i // 4, i % 4]
        ax.imshow(final_samples[i].squeeze(), cmap='gray')
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('results/generated_samples.png')
    plt.close()
    
    # Save intermediate sampling steps
    steps_to_show = [999, 800, 600, 400, 200, 0]
    fig, axes = plt.subplots(len(steps_to_show), 4, figsize=(8, 12))
    
    for step_idx, step in enumerate(steps_to_show):
        sample_img = samples[999-step]  # Reverse indexing
        for i in range(4):
            ax = axes[step_idx, i]
            ax.imshow(sample_img[i].squeeze(), cmap='gray')
            ax.set_title(f'Step {step}')
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('results/sampling_process.png')
    plt.close()
    
    return model, ddpm, losses

def experiment_different_timesteps():
    """Experiment with different number of timesteps"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 128
    epochs = 5
    learning_rate = 1e-3
    image_size = 28
    
    timesteps_list = [100, 500, 1000]
    results = {}
    
    # Dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    for timesteps in timesteps_list:
        print(f"Training with {timesteps} timesteps...")
        
        # Model
        model = SimpleUNet(in_channels=1, out_channels=1).to(device)
        ddpm = DDPM(timesteps=timesteps, device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        
        # Training
        losses = []
        model.train()
        
        for epoch in range(epochs):
            epoch_losses = []
            pbar = tqdm(dataloader, desc=f'T={timesteps}, Epoch {epoch+1}')
            for batch_idx, (data, _) in enumerate(pbar):
                data = data.to(device)
                t = torch.randint(0, timesteps, (data.shape[0],), device=device).long()
                loss = ddpm.p_losses(model, data, t)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_losses.append(loss.item())
                pbar.set_postfix({'loss': loss.item()})
                
            avg_loss = np.mean(epoch_losses)
            losses.append(avg_loss)
        
        # Generate samples
        model.eval()
        samples = ddpm.sample(model, image_size=image_size, batch_size=4, channels=1)
        results[timesteps] = {
            'model': model,
            'losses': losses,
            'samples': samples[-1]
        }
    
    # Plot comparison - FIXED VERSION
    plt.figure(figsize=(20, 5))
    
    # Loss curves
    plt.subplot(1, 4, 1)
    for timesteps in timesteps_list:
        plt.plot(results[timesteps]['losses'], label=f'T={timesteps}')
    plt.title('Training Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Sample comparison - show all 3 samples
    for i, timesteps in enumerate(timesteps_list):
        plt.subplot(1, 4, i+2)  # Positions 2, 3, 4 in a 1x4 grid
        sample = results[timesteps]['samples'][0].squeeze()
        plt.imshow(sample, cmap='gray')
        plt.title(f'Sample (T={timesteps})')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('results/timesteps_experiment.png')
    plt.close()

if __name__ == "__main__":
    # Main training
    model, ddpm, losses = train_model()
    
    # Hyperparameter experiment
    experiment_different_timesteps()
    
    print("Training completed! Check the 'results' folder for outputs.")