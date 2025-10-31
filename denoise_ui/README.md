# 🧠 Denoise UI

A **Gradio-based visual interface** for image denoising and segmentation.  
This project integrates both traditional image processing algorithms and deep learning models (such as **NLM**, **Guided Filter**, **DnCNN**, **SRMD**, etc.) to perform image denoising, segmentation, and result visualization.

---

## 🚀 Environment Setup and Execution Guide

### 1️⃣ Create the Conda Environment

Run the following command in the project root directory (where `py310_environment.yaml` is located):

```bash
conda env create -f py310_environment.yaml
```

This command will:
- Create a Conda environment named **denoise_ui_py310**  
- Install **PyTorch 2.3.0 + CUDA 11.8**  
- Install essential scientific computing, image processing, and Gradio libraries  
- Install `algos/deep_learning/MobileSAM` in editable mode  

> ⚠️ **Note:** Make sure you run the command from the project root directory; otherwise, the path `-e ./algos/deep_learning/MobileSAM` may not be resolved correctly.

---

### 2️⃣ Activate the Environment

After the environment is created, activate it with:

```bash
conda activate denoise_ui_py310
```

> If you already have this environment, you can update it with:
> ```bash
> conda env update -f py310_environment.yaml --prune
> ```

---

### 3️⃣ Run the Application

Once the environment is activated, start the application with:

```bash
python app.py
```

You should see output similar to:

```
Running on local URL:  http://127.0.0.1:7860
```

Open the link in your browser to access the interactive interface.  
You can upload sample images to perform denoising or segmentation tasks.

---

## 📂 Project Structure

```
denoise_ui/
├── app.py                           # Main entry (Gradio app)
├── py310_environment.yaml           # Conda environment configuration
├── algos/                           # Algorithm modules
│   ├── denoise.py                   # Denoising algorithm interface
│   ├── segment.py                   # Segmentation algorithm interface
│   ├── common.py                    # Common utility functions
│   └── deep_learning/               # Deep learning models
│       ├── KAIR/                    # Classic denoising models
│       └── MobileSAM/               # Lightweight segmentation model (editable install)
├── assets/
│   ├── examples/                    # Example data
│   │   ├── denoise/                 # Input noisy images
│   │   ├── ground_truth/            # Ground truth images
│   │   ├── results/                 # Denoised or segmented results
│   │   └── segment/                 # Segmentation examples
│   └── model/                       # Pretrained model weights
│       ├── denoise/
│       └── MobileSAM/
└── README.md                        # This file
```

---

## ⚙️ Optional Dependencies

If you need to export models to ONNX format or evaluate using the COCO dataset, install the following optional dependencies:

```bash
pip install onnx onnxruntime pycocotools
```

---

## 🧩 Troubleshooting

**Q1:** `ResolvePackageNotFound` error during environment creation  
> Solution: Update Conda and try again.  
> ```bash
> conda update -n base -c defaults conda
> ```

**Q2:** MobileSAM installation fails  
> Ensure that you are in the project root directory and that `algos/deep_learning/MobileSAM/setup.py` exists.  
> If you are running the command elsewhere, use an absolute path instead:  
> ```bash
> pip install -e /home/peter/denoise_ui/algos/deep_learning/MobileSAM
> ```

**Q3:** Web interface doesn’t open after running `python app.py`  
> 1. Check if the port (default 7860) is already in use.  
> 2. Disable the firewall or specify a different port manually:  
> ```bash
> python app.py --server.port 7861
> ```

---

## 👨‍💻 Author Information

**Guowei Shi (HKUST(GZ) - ROAS Thrust)**  
*Project:* Physical-based Vision UI / Denoising & Segmentation Interface  
*Date:* October 2025  