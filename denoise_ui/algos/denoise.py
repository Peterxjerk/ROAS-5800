# algos/denoise.py
import numpy as np
import cv2
import os
import torch
from .common import ensure_rgb, rgb2bgr, bgr2rgb, to_uint8_rgb, box_filter

def denoise_nlm(img, h=7, hC=7, tW=7, sW=21):
    x = ensure_rgb(img)
    bgr = rgb2bgr(x)
    out = cv2.fastNlMeansDenoisingColored(
        bgr, None,
        h=float(h), hColor=float(hC),
        templateWindowSize=int(tW),
        searchWindowSize=int(sW)
    )
    return to_uint8_rgb(bgr2rgb(out))

def guided_filter_color(I, p, r=8, eps=1e-3):
    I = ensure_rgb(I).astype(np.float32) / 255.0
    p = ensure_rgb(p).astype(np.float32) / 255.0

    mean_I_r = box_filter(I[...,0], r); mean_I_g = box_filter(I[...,1], r); mean_I_b = box_filter(I[...,2], r)
    mean_p_r = box_filter(p[...,0], r); mean_p_g = box_filter(p[...,1], r); mean_p_b = box_filter(p[...,2], r)

    cov_Ip_rr = box_filter(I[...,0]*p[...,0], r) - mean_I_r*mean_p_r
    cov_Ip_rg = box_filter(I[...,0]*p[...,1], r) - mean_I_r*mean_p_g
    cov_Ip_rb = box_filter(I[...,0]*p[...,2], r) - mean_I_r*mean_p_b
    cov_Ip_gr = box_filter(I[...,1]*p[...,0], r) - mean_I_g*mean_p_r
    cov_Ip_gg = box_filter(I[...,1]*p[...,1], r) - mean_I_g*mean_p_g
    cov_Ip_gb = box_filter(I[...,1]*p[...,2], r) - mean_I_g*mean_p_b
    cov_Ip_br = box_filter(I[...,2]*p[...,0], r) - mean_I_b*mean_p_r
    cov_Ip_bg = box_filter(I[...,2]*p[...,1], r) - mean_I_b*mean_p_g
    cov_Ip_bb = box_filter(I[...,2]*p[...,2], r) - mean_I_b*mean_p_b

    var_I_rr = box_filter(I[...,0]*I[...,0], r) - mean_I_r*mean_I_r + eps
    var_I_rg = box_filter(I[...,0]*I[...,1], r) - mean_I_r*mean_I_g
    var_I_rb = box_filter(I[...,0]*I[...,2], r) - mean_I_r*mean_I_b
    var_I_gg = box_filter(I[...,1]*I[...,1], r) - mean_I_g*mean_I_g + eps
    var_I_gb = box_filter(I[...,1]*I[...,2], r) - mean_I_g*mean_I_b
    var_I_bb = box_filter(I[...,2]*I[...,2], r) - mean_I_b*mean_I_b + eps

    det = (var_I_rr*(var_I_gg*var_I_bb - var_I_gb*var_I_gb)
           - var_I_rg*(var_I_rg*var_I_bb - var_I_gb*var_I_rb)
           + var_I_rb*(var_I_rg*var_I_gb - var_I_gg*var_I_rb))
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)

    inv_rr = (var_I_gg*var_I_bb - var_I_gb*var_I_gb) / det
    inv_rg = (var_I_rb*var_I_gb - var_I_rg*var_I_bb) / det
    inv_rb = (var_I_rg*var_I_gb - var_I_rb*var_I_gg) / det
    inv_gr = inv_rg
    inv_gg = (var_I_rr*var_I_bb - var_I_rb*var_I_rb) / det
    inv_gb = (var_I_rb*var_I_rg - var_I_rr*var_I_gb) / det
    inv_br = inv_rb
    inv_bg = inv_gb
    inv_bb = (var_I_rr*var_I_gg - var_I_rg*var_I_rg) / det

    def solve_a(cov_r, cov_g, cov_b):
        return (inv_rr*cov_r + inv_rg*cov_g + inv_rb*cov_b,
                inv_gr*cov_r + inv_gg*cov_g + inv_gb*cov_b,
                inv_br*cov_r + inv_bg*cov_g + inv_bb*cov_b)

    a_r = solve_a(cov_Ip_rr, cov_Ip_gr, cov_Ip_br)
    a_g = solve_a(cov_Ip_rg, cov_Ip_gg, cov_Ip_bg)
    a_b = solve_a(cov_Ip_rb, cov_Ip_gb, cov_Ip_bb)

    b_r = mean_p_r - (a_r[0]*mean_I_r + a_r[1]*mean_I_g + a_r[2]*mean_I_b)
    b_g = mean_p_g - (a_g[0]*mean_I_r + a_g[1]*mean_I_g + a_g[2]*mean_I_b)
    b_b = mean_p_b - (a_b[0]*mean_I_r + a_b[1]*mean_I_g + a_b[2]*mean_I_b)

    mean_a_r = (box_filter(a_r[0], r), box_filter(a_r[1], r), box_filter(a_r[2], r))
    mean_a_g = (box_filter(a_g[0], r), box_filter(a_g[1], r), box_filter(a_g[2], r))
    mean_a_b = (box_filter(a_b[0], r), box_filter(a_b[1], r), box_filter(a_b[2], r))
    mean_b_r = box_filter(b_r, r); mean_b_g = box_filter(b_g, r); mean_b_b = box_filter(b_b, r)

    q_r = mean_a_r[0]*I[...,0] + mean_a_r[1]*I[...,1] + mean_a_r[2]*I[...,2] + mean_b_r
    q_g = mean_a_g[0]*I[...,0] + mean_a_g[1]*I[...,1] + mean_a_g[2]*I[...,2] + mean_b_g
    q_b = mean_a_b[0]*I[...,0] + mean_a_b[1]*I[...,1] + mean_a_b[2]*I[...,2] + mean_b_b

    out = np.stack([q_r, q_g, q_b], axis=-1)
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return out

def guided_filter_color_wrap(img, radius=8, eps=1e-3):
    x = ensure_rgb(img)
    return guided_filter_color(x, x, r=int(radius), eps=float(eps))

# ========================== DnCNN Deep Learning Denoising ==========================

_dncnn_model_cache = {}

def denoiseDncnn(img, model_name='dncnn_25'):
    """
    DnCNN deep learning denoising
    
    Args:
        img: input image (numpy array, RGB, uint8)
        model_name: model name, one of:
            - 'dncnn_15': for noise level 15
            - 'dncnn_25': for noise level 25
            - 'dncnn_50': for noise level 50
            - 'dncnn_gray_blind': for grayscale blind denoising
            - 'dncnn_color_blind': for color blind denoising
            - 'dncnn3': for JPEG deblocking
    
    Returns:
        denoised image (numpy array, RGB, uint8)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Model configuration
    if 'color' in model_name:
        n_channels = 3
    else:
        n_channels = 1
    
    if model_name in ['dncnn_gray_blind', 'dncnn_color_blind', 'dncnn3']:
        nb = 20
    else:
        nb = 17
    
    # Load model (with caching)
    if model_name not in _dncnn_model_cache:
        model_path = os.path.join('assets', 'model', 'denoise', f'{model_name}.pth')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Import DnCNN model - reference: KAIR/main_test_dncnn.py
        import sys
        kair_path = os.path.join(os.path.dirname(__file__), 'deep_learning', 'KAIR')
        kair_path = os.path.abspath(kair_path)
        if kair_path not in sys.path:
            sys.path.insert(0, kair_path)
        
        try:
            from models.network_dncnn import DnCNN as net
        except ImportError as e:
            raise ImportError(f"Cannot import DnCNN from KAIR. KAIR path: {kair_path}. Error: {e}")
        
        model = net(in_nc=n_channels, out_nc=n_channels, nc=64, nb=nb, act_mode='R')
        model.load_state_dict(torch.load(model_path, map_location=device), strict=True)
        model.eval()
        for k, v in model.named_parameters():
            v.requires_grad = False
        model = model.to(device)
        
        _dncnn_model_cache[model_name] = model
    else:
        model = _dncnn_model_cache[model_name]
    
    # Preprocess image
    img_input = ensure_rgb(img)
    
    # For grayscale model processing color images: apply to each channel separately
    if n_channels == 1 and img_input.shape[2] == 3:
        # Process each RGB channel separately
        channels = []
        for i in range(3):
            channel = img_input[:, :, i].astype(np.float32) / 255.0
            channel = channel[np.newaxis, np.newaxis, :, :]  # Add batch and channel dims
            channel_tensor = torch.from_numpy(np.ascontiguousarray(channel)).to(device)
            
            with torch.no_grad():
                denoised = model(channel_tensor)
            
            denoised = denoised.data.squeeze().float().clamp_(0, 1).cpu().numpy()
            channels.append(denoised)
        
        # Stack channels back
        img_E = np.stack(channels, axis=-1)
        img_E = np.clip(img_E * 255.0, 0, 255).astype(np.uint8)
        
    else:
        # For color models or grayscale images
        if n_channels == 1:
            img_input = cv2.cvtColor(img_input, cv2.COLOR_RGB2GRAY)
            img_input = img_input[:, :, np.newaxis]
        
        # Convert to tensor [0, 1]
        img_L = img_input.astype(np.float32) / 255.0
        
        # HWC to CHW
        if img_L.ndim == 2:
            img_L = img_L[np.newaxis, :, :]
        else:
            img_L = np.transpose(img_L, (2, 0, 1))
        
        # Add batch dimension
        img_L = torch.from_numpy(np.ascontiguousarray(img_L)).unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            img_E = model(img_L)
        
        # Tensor to numpy
        img_E = img_E.data.squeeze().float().clamp_(0, 1).cpu().numpy()
        
        # CHW to HWC
        if img_E.ndim == 3:
            img_E = np.transpose(img_E, (1, 2, 0))
        
        # Convert back to uint8
        img_E = np.clip(img_E * 255.0, 0, 255).astype(np.uint8)
        
        # If grayscale, convert back to RGB
        if n_channels == 1 and img_E.ndim == 2:
            img_E = cv2.cvtColor(img_E, cv2.COLOR_GRAY2RGB)
    
    return img_E

# ========================== SRMD Super-Resolution + Denoising ==========================

_srmd_model_cache = {}
_srmd_pca = None

def denoiseSrmd(img, model_name='srmdnf_x2', noise_level=0):
    """
    SRMD super-resolution with denoising
    
    Args:
        img: input image (numpy array, RGB, uint8)
        model_name: model name, one of:
            - 'srmdnf_x2/x3/x4': noise-free SR (for clean images)
            - 'srmd_x2/x3/x4': SR with noise handling
        noise_level: noise level (0-255), only for srmd models
    
    Returns:
        super-resolved image (numpy array, RGB, uint8)
    """
    import re
    from scipy.io import loadmat
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Parse scale factor from model name
    sf = int(re.findall(r'\d+', model_name)[0])
    n_channels = 3
    in_nc = 18 if 'nf' in model_name else 19
    nc = 128
    nb = 12
    
    # Load PCA matrix (global, load once)
    global _srmd_pca
    if _srmd_pca is None:
        import sys
        kair_path = os.path.join(os.path.dirname(__file__), 'deep_learning', 'KAIR')
        kair_path = os.path.abspath(kair_path)
        pca_path = os.path.join(kair_path, 'kernels', 'srmd_pca_matlab.mat')
        _srmd_pca = loadmat(pca_path)['P']
    
    # Load model (with caching)
    if model_name not in _srmd_model_cache:
        model_path = os.path.join('assets', 'model', 'denoise', f'{model_name}.pth')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Import SRMD model
        import sys
        kair_path = os.path.join(os.path.dirname(__file__), 'deep_learning', 'KAIR')
        kair_path = os.path.abspath(kair_path)
        if kair_path not in sys.path:
            sys.path.insert(0, kair_path)
        
        try:
            from models.network_srmd import SRMD as net
        except ImportError as e:
            raise ImportError(f"Cannot import SRMD from KAIR. Error: {e}")
        
        model = net(in_nc=in_nc, out_nc=n_channels, nc=nc, nb=nb, upscale=sf, act_mode='R', upsample_mode='pixelshuffle')
        model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
        model.eval()
        for k, v in model.named_parameters():
            v.requires_grad = False
        model = model.to(device)
        
        _srmd_model_cache[model_name] = model
    else:
        model = _srmd_model_cache[model_name]
    
    # Create Gaussian kernel (delta-like kernel for minimal blur)
    def create_gaussian_kernel(ksize=15, sigma=0.01):
        """Create a Gaussian kernel"""
        ax = np.arange(-ksize // 2 + 1., ksize // 2 + 1.)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
        kernel = kernel / np.sum(kernel)
        return kernel
    
    kernel = create_gaussian_kernel(15, 0.01)  # Delta-like kernel
    
    # PCA dimensionality reduction
    degradation_vector = np.dot(_srmd_pca, np.reshape(kernel, (-1), order="F"))
    if 'nf' not in model_name:
        degradation_vector = np.append(degradation_vector, noise_level / 255.)
    degradation_vector = torch.from_numpy(degradation_vector).view(1, -1, 1, 1).float().to(device)
    
    # Preprocess image
    img_input = ensure_rgb(img)
    img_L = img_input.astype(np.float32) / 255.0
    
    # Modcrop for scale factor
    h, w = img_L.shape[:2]
    img_L = img_L[:h - h % sf, :w - w % sf, :]
    
    # Convert to tensor
    img_L = np.transpose(img_L, (2, 0, 1))  # HWC to CHW
    img_L = torch.from_numpy(np.ascontiguousarray(img_L)).unsqueeze(0).to(device)
    
    # Concatenate with degradation map
    degradation_map = degradation_vector.repeat(1, 1, img_L.size(-2), img_L.size(-1))
    img_L = torch.cat((img_L, degradation_map), dim=1)
    
    # Inference
    with torch.no_grad():
        img_E = model(img_L)
    
    # Tensor to numpy
    img_E = img_E.data.squeeze().float().clamp_(0, 1).cpu().numpy()
    
    # CHW to HWC
    img_E = np.transpose(img_E, (1, 2, 0))
    
    # Convert back to uint8
    img_E = np.clip(img_E * 255.0, 0, 255).astype(np.uint8)
    
    return img_E
