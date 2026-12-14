"""Corruption robustness (CIFAR-10-C). The corruption list, download and
loading live in ``trustlens.data.cifar10``; this module re-exports them for the
robustness audit so the audit code reads naturally."""

from trustlens.data.cifar10 import CIFAR10C_MD5, CIFAR10C_URL, CORRUPTIONS, prepare_cifar10c

CORRUPTION_CATEGORIES = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "frost", "fog", "brightness"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}

__all__ = ["CORRUPTIONS", "CORRUPTION_CATEGORIES", "CIFAR10C_URL", "CIFAR10C_MD5", "prepare_cifar10c"]
