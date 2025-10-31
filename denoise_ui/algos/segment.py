# algos/segment.py
import os
import sys
import numpy as np
import torch
from PIL import Image, ImageDraw

# 添加MobileSAM相关路径
_THIS_DIR = os.path.dirname(__file__)
MOBILESAM_ROOT = os.path.join(_THIS_DIR, "deep_learning", "MobileSAM")
MOBILESAM_APP = os.path.join(MOBILESAM_ROOT, "app")

# 添加到sys.path
for path in [MOBILESAM_ROOT, MOBILESAM_APP]:
    if path not in sys.path:
        sys.path.insert(0, path)

# 导入MobileSAM
from mobile_sam import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry
from utils.tools import format_results, point_prompt
from utils.tools_gradio import fast_process

# 默认权重路径
PROJ_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
DEFAULT_CKPT = os.path.join(PROJ_ROOT, "assets", "model", "MobileSAM", "mobile_sam.pt")

# 全局变量
_mobilesam_model = None
_mask_generator = None
_predictor = None


def load_mobilesam(checkpoint_path=DEFAULT_CKPT):
    """加载MobileSAM模型"""
    global _mobilesam_model, _mask_generator, _predictor
    
    if _mobilesam_model is not None:
        return _mobilesam_model, _mask_generator, _predictor
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_type = "vit_t"
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"MobileSAM权重未找到: {checkpoint_path}")
    
    mobile_sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    mobile_sam = mobile_sam.to(device=device)
    mobile_sam.eval()
    
    _mobilesam_model = mobile_sam
    _mask_generator = SamAutomaticMaskGenerator(mobile_sam)
    _predictor = SamPredictor(mobile_sam)
    
    return _mobilesam_model, _mask_generator, _predictor


@torch.no_grad()
def segment_everything(
    image,
    input_size=1024,
    better_quality=False,
    withContours=True,
    use_retina=True,
    mask_random_color=True,
):
    """Segment everything in the image"""
    _, mask_generator, _ = load_mobilesam()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 转换为PIL Image
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    input_size = int(input_size)
    w, h = image.size
    scale = input_size / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    image = image.resize((new_w, new_h))
    
    nd_image = np.array(image)
    annotations = mask_generator.generate(nd_image)
    
    fig = fast_process(
        annotations=annotations,
        image=image,
        device=device,
        scale=(1024 // input_size),
        better_quality=better_quality,
        mask_random_color=mask_random_color,
        bbox=None,
        use_retina=use_retina,
        withContours=withContours,
    )
    
    # 转换回numpy array (RGB)
    if isinstance(fig, Image.Image):
        return np.array(fig)
    return fig


def segment_with_points(
    image,
    points,
    point_labels,
    input_size=1024,
    better_quality=False,
    withContours=True,
    use_retina=True,
    mask_random_color=True,
):
    """Segment with point prompts"""
    _, _, predictor = load_mobilesam()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 转换为PIL Image
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    input_size = int(input_size)
    w, h = image.size
    scale = input_size / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    image = image.resize((new_w, new_h))
    
    # 缩放points
    scaled_points = np.array(
        [[int(x * scale) for x in point] for point in points]
    )
    scaled_point_label = np.array(point_labels)
    
    if scaled_points.size == 0:
        # 没有点，返回原图
        return np.array(image)
    
    nd_image = np.array(image)
    predictor.set_image(nd_image)
    masks, scores, logits = predictor.predict(
        point_coords=scaled_points,
        point_labels=scaled_point_label,
        multimask_output=True,
    )
    
    results = format_results(masks, scores, logits, 0)
    annotations, _ = point_prompt(
        results, scaled_points, scaled_point_label, new_h, new_w
    )
    annotations = np.array([annotations])
    
    fig = fast_process(
        annotations=annotations,
        image=image,
        device=device,
        scale=(1024 // input_size),
        better_quality=better_quality,
        mask_random_color=mask_random_color,
        bbox=None,
        use_retina=use_retina,
        withContours=withContours,
    )
    
    # 转换回numpy array
    if isinstance(fig, Image.Image):
        return np.array(fig)
    return fig


def draw_points_on_image(image, points, labels):
    """在图像上绘制点标记
    Args:
        image: numpy array or PIL Image
        points: list of [x, y]
        labels: list of labels (1 for foreground, 0 for background)
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    else:
        image = image.copy()
    
    draw = ImageDraw.Draw(image)
    point_radius = 15
    
    for (x, y), label in zip(points, labels):
        point_color = (255, 255, 0) if label == 1 else (255, 0, 255)
        draw.ellipse(
            [(x - point_radius, y - point_radius), (x + point_radius, y + point_radius)],
            fill=point_color,
        )
    
    return np.array(image)

