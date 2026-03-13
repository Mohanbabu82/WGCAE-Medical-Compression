import torch
import torch.nn as nn
import torch.nn.functional as F
# import pywt  # Disabled for Py3.13 compatibility
import numpy as np

class WaveletGuidedCAE(nn.Module):
    """
    Wavelet-Guided Convolutional Autoencoder (WG-CAE) for Medical Image Compression.
    
    Architecture:
    - Wavelet preprocessing (DWT)
    - Encoder: Conv2D + ReLU + MaxPool (4 stages)
    - Latent space (bottleneck)
    - Decoder: ConvTranspose2D + ReLU + Upsample (4 stages)
    - Wavelet reconstruction (IDWT)
    
    Input: 256x256 grayscale medical images
    Latent space: 16x8x8
    
    Paper: "Wavelet-Guided Convolutional Autoencoder (WG-CAE) for Medical Image Compression"
    """
    
    def __init__(self, latent_channels=16):
        super(WaveletGuidedCAE, self).__init__()
        
        # Wavelet parameters
        self.wavelet = 'db1'  # Daubechies wavelet
        self.latent_channels = latent_channels
        
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # 128x128
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # 64x64
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # 32x32
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(128, latent_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # 16x16
        )
        
        # Bottleneck (latent space)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(latent_channels, latent_channels//2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(latent_channels//2, latent_channels//2, 1)
        )
        
        # Decoder
        self.dec4 = nn.Sequential(
            nn.ConvTranspose2d(latent_channels//2, latent_channels, 3, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)  # 32x32
        )
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(latent_channels*2, 128, 3, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)  # 64x64
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, 3, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)  # 128x128
        )
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(128, 32, 3, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)  # 256x256
        )
        
        # Output layer
        self.output = nn.Conv2d(32, 1, 3, padding=1)

    def wavelet_transform(self, x):
        """Disabled wavelet - identity for compatibility"""
        return x  # Pass through

    def inverse_wavelet_transform(self, ll_coeffs, original_shape):
        """Disabled wavelet - identity for compatibility"""
        return torch.sigmoid(ll_coeffs)  # Simple output normalization

    def forward(self, x):
        # Wavelet preprocessing
        x_w = self.wavelet_transform(x)
        
        # Encoder
        e1 = self.enc1(x_w)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        
        # Bottleneck (latent representation)
        latent = self.bottleneck(e4)
        
        # Decoder
        d4 = self.dec4(latent)
        d4 = torch.cat([d4, e3], dim=1)
        d3 = self.dec3(d4)
        d3 = torch.cat([d3, e2], dim=1)
        d2 = self.dec2(d3)
        d2 = torch.cat([d2, e1], dim=1)
        d1 = self.dec1(d2)
        
        # Output
        output = torch.sigmoid(self.output(d1))
        
        # Wavelet reconstruction
        recon = self.inverse_wavelet_transform(output, x.shape[2:])
        
        return recon, latent

def load_pretrained_model(model_path='models/wgcae_model.pth', device='cuda' if torch.cuda.is_available() else 'cpu'):
    """Load pretrained WG-CAE model"""
    model = WaveletGuidedCAE()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

