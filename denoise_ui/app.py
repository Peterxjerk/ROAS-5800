# app.py
# Physical-based Vision for Robotics — Low-level Vision Toolkit (MobileSAM-style layout)
# pip install gradio opencv-python numpy pillow

import warnings
# 抑制所有警告信息
warnings.filterwarnings('ignore')

import os
import gradio as gr
import numpy as np
import cv2
from PIL import Image

TITLE = "Physical-based Vision for Robotics: Low-level UI"
DESC  = "## Physical-based Vision for Robotics — Low-level Vision Toolkit"

from algos import (
    denoise_nlm, guided_filter_color_wrap, denoiseDncnn, denoiseSrmd,
    segment_everything, segment_with_points, draw_points_on_image,
)


# ========================== Samples ==========================
DENOISE_EXAMPLE_DIR = "assets/examples/denoise"
SMOOTH_EXAMPLE_DIR  = "assets/examples/smooth"
SHADOW_EXAMPLE_DIR  = "assets/examples/shadow"
SEGMENT_EXAMPLE_DIR = "assets/examples/segment"
EXAMPLE_DIR = "assets/examples/"
os.makedirs(EXAMPLE_DIR, exist_ok=True)

# def _scan_samples(example_dir=EXAMPLE_DIR):
#     exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
#     samples = []
#     if os.path.isdir(example_dir):
#         for fn in sorted(os.listdir(example_dir)):
#             if os.path.splitext(fn.lower())[1] in exts:
#                 path = os.path.join(example_dir, fn)
#                 name = os.path.splitext(fn)[0]
#                 samples.append((name, path))
#     return samples

def _scan_samples(example_dir, with_mask=False, mask_suffix="_mask"):
    """
    扫描示例图片目录 example_dir 下的样例。
    如果 with_mask=True，则自动查找同名 mask 文件。
      - mask 文件命名规则：name + mask_suffix + 同扩展名（或 .png）
      - 例如: scene1.jpg 对应 scene1_mask.png

    返回：
        若 with_mask=False: [(name, img_path)]
        若 with_mask=True : [(name, img_path, mask_path或None)]
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    samples = []

    if not os.path.isdir(example_dir):
        return samples

    for fn in sorted(os.listdir(example_dir)):
        ext = os.path.splitext(fn.lower())[1]
        if ext not in exts:
            continue

        # 跳过 mask 文件本身（防止重复加入）
        if mask_suffix in fn:
            continue

        img_path = os.path.join(example_dir, fn)
        name = os.path.splitext(fn)[0]
        if not with_mask:
            samples.append((name, img_path))
        else:
            # 尝试自动找 mask
            mask_candidates = [
                os.path.join(example_dir, name + mask_suffix + ext),
                os.path.join(example_dir, name + mask_suffix + ".png"),
                os.path.join(example_dir, name + mask_suffix + ".jpg"),
            ]
            mask_path = next((m for m in mask_candidates if os.path.exists(m)), None)
            samples.append((name, img_path, mask_path))
    return samples


DENOISE_SAMPLES = _scan_samples(DENOISE_EXAMPLE_DIR)
DENOISE_EXAMPLE_IMAGES = [p for _, p in DENOISE_SAMPLES]
SMOOTH_SAMPLES = _scan_samples(SMOOTH_EXAMPLE_DIR)
SMOOTH_EXAMPLE_IMAGES = [p for _, p in SMOOTH_SAMPLES]
SHADOW_SAMPLES = _scan_samples(SHADOW_EXAMPLE_DIR, with_mask=True)
SHADOW_EXAMPLE_IMAGES = [img for _, img, _ in SHADOW_SAMPLES]  # 只有图片，给HSV和Guided用
SEGMENT_SAMPLES = _scan_samples(SEGMENT_EXAMPLE_DIR)
SEGMENT_EXAMPLE_IMAGES = [p for _, p in SEGMENT_SAMPLES]

# ========================== UI ==========================
with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(DESC)

    with gr.Tabs():
        # ------------------ Tab 1: Denoising ------------------
        with gr.Tab("Denoising (NLM / Guided / DnCNN / SRMD)"):
            with gr.Row():
                # 左列：Input + Params + Method/Run/Restart + Examples
                with gr.Column(scale=1, min_width=320):
                    in_img = gr.Image(type="numpy", label="Input")
                    gr.Markdown("Try some of the examples below ⬇️")
                    gr.Examples(
                        examples=[[p] for p in DENOISE_EXAMPLE_IMAGES],
                        inputs=[in_img],
                        examples_per_page=6,
                        cache_examples=False
                    )
                    with gr.Row():
                        method_dn = gr.Radio(["NLM", "Guided", "DnCNN", "SRMD"], value="NLM", label="Method")
                    
                    with gr.Accordion("Parameters", open=True):
                        with gr.Column(visible=True) as dn_nlm_row:
                            h  = gr.Slider(1, 20, value=7, step=1,  label="h (luma strength)")
                            hC = gr.Slider(1, 20, value=7, step=1,  label="hColor (chroma strength)")
                            tW = gr.Slider(3, 21, value=7, step=2,  label="template window")
                            sW = gr.Slider(7, 35, value=21, step=2, label="search window")
                        with gr.Column(visible=False) as dn_guided_row:
                            r_dn   = gr.Slider(2, 32, value=8, step=1,     label="radius")
                            eps_dn = gr.Slider(1e-5, 1e-2, value=1e-3, step=1e-5, label="eps")
                        with gr.Column(visible=False) as dn_dncnn_row:
                            dncnn_model = gr.Radio(
                                choices=[
                                    "dncnn_15 (noise level σ=15)",
                                    "dncnn_25 (noise level σ=25)",
                                    "dncnn_50 (noise level σ=50)"
                                ],
                                value="dncnn_25 (noise level σ=25)",
                                label="Model Selection"
                            )
                            gr.Markdown(
                                "💡 **Tip**: Choose the model based on your image's noise level. "
                                "These models work best on images with actual noise."
                            )
                        with gr.Column(visible=False) as dn_srmd_row:
                            srmd_model = gr.Radio(
                                choices=[
                                    # "srmdnf_x2 (2x SR, noise-free)",
                                    # "srmdnf_x3 (3x SR, noise-free)",
                                    # "srmdnf_x4 (4x SR, noise-free)",
                                    "srmd_x2 (2x SR + denoise)",
                                    "srmd_x3 (3x SR + denoise)",
                                    "srmd_x4 (4x SR + denoise)"
                                ],
                                value="srmd_x2 (2x SR + denoise)",
                                label="Model Selection"
                            )
                            srmd_noise = gr.Slider(0, 50, value=40, step=1, label="Noise Level (only for srmd models)")
                            gr.Markdown(
                                "💡 **Tip**: SRMD performs super-resolution + optional denoising. "
                            )
                        with gr.Row():
                            dn_run_btn     = gr.Button("Run",     variant="primary")
                            dn_clear_btn   = gr.Button("Restart", variant="secondary")

                    # with gr.Row():
                    #     with gr.Column(scale=1, min_width=160):
                    #         method_dn = gr.Radio(["NLM", "Guided", "DnCNN"], value="NLM", label="Method")
                    #     with gr.Column(scale=1, min_width=160):
                    #         dn_run_btn     = gr.Button("Run",     variant="primary")
                    #         dn_clear_btn   = gr.Button("Restart", variant="secondary")

            
                # 右列：Output
                with gr.Column(scale=1):
                    out_img = gr.Image(type="numpy", label="Output")

            def dn_toggle(m):
                return [
                    gr.update(visible=(m == "NLM")),
                    gr.update(visible=(m == "Guided")),
                    gr.update(visible=(m == "DnCNN")),
                    gr.update(visible=(m == "SRMD"))
                ]
            method_dn.change(dn_toggle, [method_dn], [dn_nlm_row, dn_guided_row, dn_dncnn_row, dn_srmd_row])

            def run_denoise(img, m, h_, hC_, tW_, sW_, r_, eps_, dncnn_m, srmd_m, srmd_n):
                if img is None:
                    return None
                try:
                    if m == "NLM":
                        return denoise_nlm(img, h_, hC_, tW_, sW_)
                    elif m == "Guided":
                        return guided_filter_color_wrap(img, r_, eps_)
                    elif m == "DnCNN":
                        # Extract model name from display text
                        model_name = dncnn_m.split(' ')[0]
                        return denoiseDncnn(img, model_name)
                    elif m == "SRMD":
                        # Extract model name from display text
                        model_name = srmd_m.split(' ')[0]
                        return denoiseSrmd(img, model_name, int(srmd_n))
                    else:
                        return img
                except Exception as e:
                    print(f"Error in denoising: {e}")
                    import traceback
                    traceback.print_exc()
                    return img

            dn_run_btn.click(
                run_denoise,
                inputs=[in_img, method_dn, h, hC, tW, sW, r_dn, eps_dn, dncnn_model, srmd_model, srmd_noise],
                outputs=out_img
            )
            dn_clear_btn.click(lambda: (None, None), outputs=[in_img, out_img])

        # ------------- Tab 2: Segment ------------------
        with gr.Tab("Segment (MobileSAM)"):
            gr.Markdown("### Faster Segment Anything (MobileSAM)")
            gr.Markdown("Click on image to add points: Add Mask (foreground) or Remove Area (background)")
            
            # 全局变量：存储点击的点
            seg_points = gr.State([])
            seg_labels = gr.State([])
            
            with gr.Row():
                with gr.Column(scale=1, min_width=320):
                    in_img4 = gr.Image(type="numpy", label="Input")
                    gr.Markdown("Try some of the examples below ⬇️")
                    gr.Examples(
                        examples=[[p] for p in SEGMENT_EXAMPLE_IMAGES],
                        inputs=[in_img4],
                        examples_per_page=6,
                        cache_examples=False
                    )
                    # 点选模式选择
                    point_mode = gr.Radio(
                        ["Add Mask", "Remove Area"],
                        value="Add Mask",
                        label="Point Mode"
                    )
                    
                    with gr.Accordion("Parameters", open=True):
                        input_size_slider = gr.Slider(
                            minimum=512,
                            maximum=1024,
                            value=1024,
                            step=64,
                            label="Input Size",
                            info="Model trained on 1024"
                        )
                        with_contours = gr.Checkbox(
                            value=True,
                            label="With Contours",
                            info="Draw mask edges"
                        )
                    
                    with gr.Row():
                        with gr.Column(scale=1, min_width=160):
                            seg_everything_btn = gr.Button("Segment Everything", variant="primary")
                            seg_points_btn = gr.Button("Segment with Points", variant="primary")
                        with gr.Column(scale=1, min_width=160):
                            seg_clear_btn = gr.Button("Clear", variant="secondary")
                
                with gr.Column(scale=1):
                    out_img4 = gr.Image(type="numpy", label="Output")
            
            # 处理点击事件
            def add_point(image, points, labels, mode, evt: gr.SelectData):
                if image is None:
                    return image, points, labels
                
                x, y = evt.index[0], evt.index[1]
                label = 1 if mode == "Add Mask" else 0
                
                points.append([x, y])
                labels.append(label)
                
                # 在图像上绘制点
                marked_image = draw_points_on_image(image, points, labels)
                return marked_image, points, labels
            
            # 点击图片添加点
            in_img4.select(
                add_point,
                inputs=[in_img4, seg_points, seg_labels, point_mode],
                outputs=[in_img4, seg_points, seg_labels]
            )
            
            # Segment Everything
            def run_segment_everything(img, input_size, with_cont):
                if img is None:
                    return None
                try:
                    result = segment_everything(
                        img,
                        input_size=input_size,
                        withContours=with_cont
                    )
                    return result
                except Exception as e:
                    print(f"Error: {e}")
                    return img
            
            seg_everything_btn.click(
                run_segment_everything,
                inputs=[in_img4, input_size_slider, with_contours],
                outputs=out_img4
            )
            
            # Segment with Points
            def run_segment_points(img, points, labels, input_size, with_cont):
                if img is None:
                    return None
                if len(points) == 0:
                    print("No points selected")
                    return img
                try:
                    result = segment_with_points(
                        img,
                        points=points,
                        point_labels=labels,
                        input_size=input_size,
                        withContours=with_cont
                    )
                    return result
                except Exception as e:
                    print(f"Error: {e}")
                    return img
            
            seg_points_btn.click(
                run_segment_points,
                inputs=[in_img4, seg_points, seg_labels, input_size_slider, with_contours],
                outputs=out_img4
            )
            
            # Clear
            def clear_all():
                return None, None, [], []
            
            seg_clear_btn.click(
                clear_all,
                outputs=[in_img4, out_img4, seg_points, seg_labels]
            )

       

# Launch
demo.queue(max_size=32).launch(server_name="127.0.0.1", server_port=7860, share=False)
