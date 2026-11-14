"""DreamMotion (ECCV 2024) re-implementation on top of diffusers' Zeroscope pipeline.

Modules
-------
video_io   : read / write frame sequences
model      : Zeroscope wrapper (VAE encode/decode, prompt encoding, eps prediction with CFG)
features   : hooks that record self-attention keys from the UNet decoder (for S-SSM / T-SSM)
losses     : video DDS gradient, spatial / temporal self-similarity losses
optimize   : the main latent-optimisation loop
metrics    : CLIP-T, CLIP-F, Frame-LPIPS
"""
