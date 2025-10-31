# 🧠 Denoise UI

基于 **Gradio** 的图像去噪与分割可视化界面。  
本项目集成了传统图像处理算法与深度学习模型（如 **NLM**， **Guided Filter**，**DnCNN**， **SRMD** 等），用于对噪声图像进行去噪、分割及结果可视化。

---

## 🚀 环境安装与运行说明

### 1️⃣ 创建 Conda 环境

在项目根目录（包含 `py310_environment.yaml` 的目录）执行以下命令：

```bash
conda env create -f py310_environment.yaml
```

该命令将自动：
- 创建名为 **denoise_ui_py310** 的 Conda 环境  
- 安装 PyTorch 2.3.0 + CUDA 11.8  
- 安装常见科学计算、图像处理与 Gradio 库  
- 以可编辑模式安装 `algos/deep_learning/MobileSAM` 模块  

> ⚠️ 注意：请确保当前工作路径为项目根目录，否则 `-e ./algos/deep_learning/MobileSAM` 的路径将无法解析。

---

### 2️⃣ 激活环境

创建成功后，执行以下命令以激活环境：

```bash
conda activate denoise_ui_py310
```

> 如果你之前已有该环境，可使用以下命令更新依赖：
> ```bash
> conda env update -f py310_environment.yaml --prune
> ```

---

### 3️⃣ 运行应用

在激活环境后，直接运行主程序：

```bash
python app.py
```

运行后将看到类似输出：

```
Running on local URL:  http://127.0.0.1:7860
```

打开浏览器访问该链接，即可进入交互式界面，上传示例图片进行去噪或分割实验。

---

## 📂 项目结构

```
denoise_ui/
├── app.py                           # 主入口（Gradio 应用）
├── py310_environment.yaml           # Conda 环境配置文件
├── algos/                           # 算法模块目录
│   ├── denoise.py                   # 图像去噪算法接口
│   ├── segment.py                   # 图像分割算法接口
│   ├── common.py                    # 公共工具函数
│   └── deep_learning/               # 深度学习算法目录
│       ├── KAIR/                    # 经典去噪模型实现
│       └── MobileSAM/               # 轻量级分割模型（支持 -e 安装）
├── assets/
│   ├── examples/                    # 示例数据
│   │   ├── denoise/                 # 输入噪声图像
│   │   ├── ground_truth/            # 对应的 GT 图像
│   │   ├── results/                 # 去噪或分割结果
│   │   └── segment/                 # 分割任务样例
│   └── model/                       # 模型权重存放目录
│       ├── denoise/
│       └── MobileSAM/
└── README.md                        # 本文件
```

---

## ⚙️ 可选依赖

若需要导出模型为 ONNX 或进行 COCO 格式评测，可选安装以下依赖：

```bash
pip install onnx onnxruntime pycocotools
```

---

## 🧩 常见问题

**Q1:** 环境创建时报错 `ResolvePackageNotFound`  
> 解决方法：更新 Conda 并重试。
> ```bash
> conda update -n base -c defaults conda
> ```

**Q2:** MobileSAM 安装失败  
> 检查当前路径是否为项目根目录，并确保存在 `algos/deep_learning/MobileSAM/setup.py`。  
> 若不在根目录，可用绝对路径安装：
> ```bash
> pip install -e /home/peter/denoise_ui/algos/deep_learning/MobileSAM
> ```

**Q3:** 运行 `python app.py` 后界面打不开  
> 1. 检查终端输出的端口号是否被占用  
> 2. 关闭防火墙或使用 `--server.port` 指定新端口：
> ```bash
> python app.py --server.port 7861
> ```

---

## 🧑‍💻 作者信息

**Guowei Shi (HKUST(GZ) - ROAS Thrust)**  
*Project:* Physical-based Vision UI / Denoising & Segmentation Interface  
*Date:* 2025-10  
