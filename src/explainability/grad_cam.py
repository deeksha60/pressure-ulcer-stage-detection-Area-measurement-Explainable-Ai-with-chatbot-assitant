import torch
import numpy as np
import cv2
from PIL import Image

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Keep hook handles so we can remove them after one Grad-CAM call.
        self._fwd_handle = target_layer.register_forward_hook(self.save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self.save_gradient)
        
    def remove_hooks(self):
        try:
            self._fwd_handle.remove()
        except Exception:
            pass
        try:
            self._bwd_handle.remove()
        except Exception:
            pass
        
    def save_activation(self, module, input, output):
        self.activations = output.detach()
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
        
    def generate(self, input_image, class_idx=None):
        self.model.eval()
        
        # Important: Grad-CAM needs gradients
        input_image.requires_grad_(True)
        
        outputs = self.model(input_image)
        
        if class_idx is None:
            class_idx = torch.argmax(outputs).item()
            
        score = outputs[:, class_idx].sum()
        self.model.zero_grad()
        score.backward()
        
        # Pull the gradients and pool them
        gradients = self.gradients.data.cpu().numpy()[0]
        activations = self.activations.data.cpu().numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (input_image.shape[3], input_image.shape[2]))
        if np.max(cam) != 0:
            cam = cam / np.max(cam)
            
        return cam, class_idx

def apply_heatmap(image_path, heatmap):
    """
    Overlays the Grad-CAM heatmap on the original image.
    """
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = heatmap * 0.4 + img
    return np.uint8(superimposed_img)

def apply_heatmap_rgb(pil_image, heatmap, alpha=0.4):
    """
    Overlay a heatmap onto a PIL image (returns an RGB numpy image).
    """
    # Work on a fixed size to match model input expectations.
    pil_resized = pil_image.resize((224, 224))
    img_rgb = np.array(pil_resized)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    heatmap_resized = cv2.resize(heatmap, (img_bgr.shape[1], img_bgr.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay_bgr = heatmap_color * alpha + img_bgr
    overlay_rgb = cv2.cvtColor(np.uint8(overlay_bgr), cv2.COLOR_BGR2RGB)
    return overlay_rgb

def get_resnet50_target_layer(model):
    """
    Choose the last convolution layer for ResNet-style models.
    """
    # Typical ResNet50 last conv in the final bottleneck.
    try:
        return model.layer4[-1].conv3
    except Exception:
        pass
    try:
        return model.layer4[-1].conv2
    except Exception:
        pass

    # Fallback: try the last layer4 module.
    return model.layer4[-1]

def compute_gradcam_heatmap(model, input_tensor, class_idx=None, target_layer=None):
    """
    Compute Grad-CAM heatmap for a single image tensor.

    Returns: (heatmap_numpy_float32, used_class_idx)
    """
    if target_layer is None:
        target_layer = get_resnet50_target_layer(model)

    gradcam = GradCAM(model, target_layer)
    try:
        cam, used_idx = gradcam.generate(input_tensor, class_idx=class_idx)
        return cam, used_idx
    finally:
        gradcam.remove_hooks()
