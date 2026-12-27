"""Domain shift simulation utilities."""
import cv2
import numpy as np
from typing import Tuple, Optional


class DomainSimulator:
    """Simulates domain shifts through various image degradations."""

    @staticmethod
    def add_gaussian_blur(
        image: np.ndarray,
        kernel_size: Tuple[int, int] = (5, 5),
        sigma: float = 1.0
    ) -> np.ndarray:
        """Add Gaussian blur to simulate image degradation."""
        return cv2.GaussianBlur(image, kernel_size, sigma)

    @staticmethod
    def add_gaussian_noise(
        image: np.ndarray,
        mean: float = 0.0,
        std: float = 0.02
    ) -> np.ndarray:
        """Add Gaussian noise to image."""
        noise = np.random.normal(mean, std, image.shape)
        noisy_image = np.clip(image + noise, 0, 1 if image.max() <= 1 else 255)
        return noisy_image.astype(image.dtype)

    @staticmethod
    def add_poisson_noise(image: np.ndarray) -> np.ndarray:
        """Add Poisson noise (shot noise) to image."""
        # Assuming image is in [0, 1]
        if image.max() > 1:
            image = image / 255.0
        
        noisy = np.random.poisson(image * 255) / 255.0
        return np.clip(noisy, 0, 1).astype(image.dtype)

    @staticmethod
    def reduce_contrast(
        image: np.ndarray,
        factor: float = 0.5
    ) -> np.ndarray:
        """Reduce image contrast."""
        # Assume image is in [0, 1]
        mean = image.mean()
        reduced = mean + factor * (image - mean)
        return np.clip(reduced, 0, 1).astype(image.dtype)

    @staticmethod
    def add_motion_blur(
        image: np.ndarray,
        kernel_size: int = 15,
        angle: float = 45.0
    ) -> np.ndarray:
        """Add motion blur to simulate motion artifacts."""
        # Create motion blur kernel
        kernel = cv2.getRotationMatrix2D(
            (kernel_size // 2, kernel_size // 2), angle, 1.0
        )
        kernel = cv2.warpAffine(
            np.eye(kernel_size),
            kernel,
            (kernel_size, kernel_size)
        )
        kernel = kernel / kernel.sum()
        
        # Apply motion blur
        return cv2.filter2D(image, -1, kernel)

    @staticmethod
    def add_compression_artifacts(
        image: np.ndarray,
        quality: int = 75
    ) -> np.ndarray:
        """Simulate JPEG compression artifacts."""
        # Convert to 0-255 range if needed
        is_normalized = image.max() <= 1.0
        if is_normalized:
            image = (image * 255).astype(np.uint8)
        
        # JPEG compression
        _, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE if len(image.shape) == 2 else cv2.IMREAD_COLOR)
        
        # Convert back to normalized if needed
        if is_normalized:
            decoded = decoded.astype(np.float32) / 255.0
        
        return decoded

    @staticmethod
    def add_brightness_variation(
        image: np.ndarray,
        factor: float = 1.2
    ) -> np.ndarray:
        """Adjust image brightness."""
        adjusted = np.clip(image * factor, 0, 1 if image.max() <= 1 else 255)
        return adjusted.astype(image.dtype)

    @staticmethod
    def create_clean_domain(image: np.ndarray) -> np.ndarray:
        """D1: Clean domain - minimal processing."""
        # Slight CLAHE for enhancement
        if len(image.shape) == 2:
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            return clahe.apply(image)
        return image

    @staticmethod
    def create_degraded_domain(image: np.ndarray) -> np.ndarray:
        """D2: Degraded domain - moderate degradations."""
        # Apply moderate degradations
        simulator = DomainSimulator()
        
        # Blur
        image = simulator.add_gaussian_blur(image, kernel_size=(3, 3), sigma=0.7)
        
        # Stronger contrast reduction
        if image.max() <= 1:
            image = simulator.reduce_contrast(image, factor=0.6)
        else:
            image = image.astype(np.float32) / 255.0
            image = simulator.reduce_contrast(image, factor=0.6)
            image = (image * 255).astype(np.uint8)
        
        # Brightness variation (slight darkening)
        if image.max() <= 1:
            image = simulator.add_brightness_variation(image, factor=0.85)
        else:
            image = image.astype(np.float32) / 255.0
            image = simulator.add_brightness_variation(image, factor=0.85)
            image = (image * 255).astype(np.uint8)
        
        # Add mild noise
        if image.max() <= 1:
            image = simulator.add_gaussian_noise(image, std=0.015)
        else:
            image = image.astype(np.float32) / 255.0
            image = simulator.add_gaussian_noise(image, std=0.015)
            image = (image * 255).astype(np.uint8)
        
        return image

    @staticmethod
    def create_heavy_degraded_domain(image: np.ndarray) -> np.ndarray:
        """D3: Heavy degradation domain - severe degradations."""
        simulator = DomainSimulator()
        
        # Convert to normalized format
        if image.max() > 1:
            image = image.astype(np.float32) / 255.0
        
        # Strong blur
        image = simulator.add_gaussian_blur(image, kernel_size=(7, 7), sigma=1.5)
        image = (image * 255).astype(np.uint8)
        
        # Very aggressive contrast reduction
        image = image.astype(np.float32) / 255.0
        image = simulator.reduce_contrast(image, factor=0.3)
        
        # Compression artifacts (more aggressive)
        image = (image * 255).astype(np.uint8)
        image = simulator.add_compression_artifacts(image, quality=50)
        image = image.astype(np.float32) / 255.0
        
        # Strong brightness reduction
        image = simulator.add_brightness_variation(image, factor=0.75)
        
        # More noise
        image = simulator.add_gaussian_noise(image, std=0.04)
        image = simulator.add_poisson_noise(image)
        
        return image
