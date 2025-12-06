瓦林根航拍图像建筑物实例分割数据集(已转为标准coco格式)
城市:德国瓦林根
规模:714张图像，2939栋建筑物
地面分辨率:9cm
用途:mask rcnn等网络的训练与测试


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/83a26691cf614ed28cb99d12b23cd3fe.png)

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/49152ddf0cb143ccbce0ff642f7c11d2.png)

```
wurzburg_aerial_dataset/
├── images/
│   ├── img_00001.jpg
│   ├── img_00002.jpg
│   └── ...
└── annotations/
    ├── instances_default.json  # COCO格式的标注文件
```


当然，使用Mask R-CNN进行训练和测试是一个常见的任务。我们将使用Detectron2库来实现这一目标。Detectron2是由Facebook AI Research开发的一个强大的计算机视觉库，特别适合处理实例分割任务。

### 环境准备

首先，确保你已经安装了Detectron2和其他必要的Python库：

```bash
# 安装pytorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118  # 根据你的CUDA版本选择合适的命令

# 安装detectron2
pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/index.html  # 根据你的CUDA版本选择合适的命令

# 安装其他必要的库
pip install numpy opencv-python-headless matplotlib pycocotools
```

### 数据集结构
假设你的数据集目录结构如下：
```
wurzburg_aerial_dataset/
├── images/
│   ├── img_00001.jpg
│   ├── img_00002.jpg
│   └── ...
└── annotations/
    ├── instances_default.json  # COCO格式的标注文件
```

### 创建配置文件 `config.yaml`
我们需要创建一个配置文件来描述训练参数和数据集路径。Detectron2提供了许多预定义的配置文件，我们可以在此基础上进行修改。



### 注册数据集
我们需要注册数据集以便Detectron2能够找到并加载它们。



### 编写训练脚本
下面是一个完整的训练脚本，用于使用Mask R-CNN训练建筑物实例分割数据集：



### 运行训练脚本
将上述代码保存为一个Python文件（例如 `train_wurzburg_maskrcnn.py`），然后在终端中运行：
```bash
python train_wurzburg_maskrcnn.py --config-file config.yaml
```

### 解释
1. **注册数据集**: 使用 `register_coco_instances` 函数注册训练和验证数据集。
2. **设置日志记录器**: 使用 `setup_logger` 设置日志记录器。
3. **配置文件**: 使用 `get_cfg` 加载配置文件，并根据需要进行调整。
4. **自定义评估器**: 继承 `DefaultTrainer` 并重写 `build_evaluator` 方法以使用 `COCOEvaluator`。
5. **主函数**: 设置参数、构建模型、加载权重、启动训练或评估。

### 可视化预测结果

#### 使用 Detectron2 进行预测和可视化
Detectron2 提供了方便的工具来进行预测和可视化。以下是一个完整的脚本，用于加载训练好的模型并对测试集中的图像进行预测和可视化：

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0d886a6409a04df98056b96eae5f4c48.png)


### 解释
1. **注册数据集**: 使用 `register_coco_instances` 函数注册训练和验证数据集。
2. **加载配置文件**: 使用 `get_cfg` 加载配置文件，并指定训练好的模型权重路径。
3. **构建模型**: 使用 `build_model` 构建模型并加载权重。
4. **测试集路径**: 指定测试集图像路径。
5. **创建输出目录**: 创建用于保存结果图像的目录。
6. **获取元数据**: 获取数据集的元数据信息。
7. **遍历测试集中的所有图像**: 使用 `Path('./wurzburg_aerial_dataset/images').glob('*.jpg')` 获取所有测试图像路径。
8. **读取图像**: 使用 `cv2.imread()` 读取图像。
9. **预测**: 使用训练好的模型对图像进行预测。
10. **可视化**: 使用 `Visualizer` 将预测结果绘制到图像上。
11. **保存结果图像**: 将处理后的图像保存到指定的输出目录。

### 运行脚本
将上述代码保存为一个Python文件（例如 `evaluate_and_visualize_wurzburg_maskrcnn.py`），然后在终端中运行：
```bash
python evaluate_and_visualize_wurzburg_maskrcnn.py
```

### 结果
运行脚本后，你会在 `./wurzburg_aerial_dataset/output` 目录中看到带有预测结果的图像。这些图像会在检测到的建筑物上绘制边界框、标签和掩码。

通过这些步骤，你可以全面地评估和可视化你的建筑物实例分割模型的表现。如果需要进一步优化模型，可以根据评估结果调整超参数或增加数据增强技术。

使用Mask R-CNN评估和可视化瓦林根航拍图像建筑物实例分割数据集

```bash
import cv2
import numpy as np
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.utils.visualizer import Visualizer
from detectron2.data.datasets import register_coco_instances
from pathlib import Path

# 注册数据集
register_coco_instances("wurzburg_train", {}, "./wurzburg_aerial_dataset/annotations/instances_default.json", "./wurzburg_aerial_dataset/images")
register_coco_instances("wurzburg_val", {}, "./wurzburg_aerial_dataset/annotations/instances_default.json", "./wurzburg_aerial_dataset/images")

# 加载配置文件
cfg = get_cfg()
cfg.merge_from_file("./config.yaml")
cfg.MODEL.WEIGHTS = "./output/model_final.pth"  # 替换为你训练好的模型路径
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # 设置置信度阈值

# 构建模型
model = build_model(cfg)
DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
model.eval()

# 测试集路径
test_image_dir = Path('./wurzburg_aerial_dataset/images')

# 创建输出目录
output_dir = Path('./wurzburg_aerial_dataset/output')
if not output_dir.exists():
    output_dir.mkdir(parents=True, exist_ok=True)

# 获取元数据
metadata = MetadataCatalog.get("wurzburg_val")

# 遍历测试集中的所有图像
for image_path in test_image_dir.glob('*.jpg'):
    # 读取图像
    image = cv2.imread(str(image_path))
    
    # 预测
    outputs = model([{"image": torch.as_tensor(image.transpose(2, 0, 1))}])[0]
    
    # 可视化
    v = Visualizer(image[:, :, ::-1], metadata=metadata, scale=1.2)
    out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
    
    # 保存结果图像
    output_path = output_dir / image_path.name
    cv2.imwrite(str(output_path), out.get_image()[:, :, ::-1])

print("预测和可视化完成，结果保存在 ./wurzburg_aerial_dataset/output 目录中")




```

