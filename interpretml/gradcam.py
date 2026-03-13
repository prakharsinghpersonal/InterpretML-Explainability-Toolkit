"""
InterpretML — Grad-CAM Implementation
Gradient-weighted Class Activation Mapping for CNN interpretability.
"""

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM: Visual explanations from deep networks.

    Computes a heatmap showing which spatial regions of an image contributed
    most to a prediction. Works by:
    1. Forward pass — cache activations from last conv layer
    2. Backward pass — compute gradients of target class w.r.t. activations
    3. Weight activations by global-average-pooled gradients
    4. Apply ReLU (only positive contributions)

    At Ultragenic, Grad-CAM revealed the model was focusing on background
    artifacts instead of actual objects — leading to targeted augmentation
    that improved F1 from 0.68 to 0.84.

    Args:
        model: PyTorch CNN model
        target_layer: The convolutional layer to extract CAM from
                      (typically the last conv layer, e.g., model.layer4[-1])
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        # Register hooks
        self._forward_hook = target_layer.register_forward_hook(self._save_activation)
        self._backward_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        """Cache forward activations."""
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        """Cache backward gradients."""
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):
        """Generate Grad-CAM heatmap.

        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Class to explain. If None, uses predicted class.

        Returns:
            Heatmap as numpy array (H, W) in [0, 1]
        """
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass for target class
        self.model.zero_grad()
        output[0, target_class].backward()

        # Compute weights: global average pooling of gradients
        # Shape: (1, C, H, W) → (1, C, 1, 1)
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)

        # Weighted sum of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)

        # ReLU — only positive contributions matter
        cam = F.relu(cam)

        # Upsample to input size
        cam = F.interpolate(cam, size=input_tensor.shape[2:],
                           mode='bilinear', align_corners=False)

        # Normalize to [0, 1]
        cam = cam.squeeze()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.cpu().numpy()

    def generate_batch(self, input_batch, target_classes=None):
        """Generate Grad-CAM for a batch of images.

        Args:
            input_batch: Batch of images (B, C, H, W)
            target_classes: List of target classes (length B)

        Returns:
            List of heatmaps
        """
        heatmaps = []
        for i in range(input_batch.shape[0]):
            target = target_classes[i] if target_classes else None
            heatmap = self.generate(input_batch[i:i+1], target)
            heatmaps.append(heatmap)
        return heatmaps

    def overlay_heatmap(self, image, heatmap, alpha=0.4, colormap='jet'):
        """Overlay Grad-CAM heatmap on original image.

        Args:
            image: Original image (H, W, 3) in [0, 255]
            heatmap: Grad-CAM heatmap (H, W) in [0, 1]
            alpha: Overlay transparency
            colormap: Matplotlib colormap name

        Returns:
            Blended image (H, W, 3)
        """
        import cv2

        # Convert heatmap to color
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        # Blend
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)

        blended = cv2.addWeighted(image, 1 - alpha, heatmap_color, alpha, 0)
        return blended

    def cleanup(self):
        """Remove hooks to prevent memory leaks."""
        self._forward_hook.remove()
        self._backward_hook.remove()

    def __del__(self):
        self.cleanup()
