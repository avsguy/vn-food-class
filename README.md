
Models: YOLO26n-cls, ResNet50, EfficientNet-B0, DenseNet121, ConvNeXt-Tiny.

---

## prerequisites

This code is written based on a Windows system.

Put all the files in a folder in your PC.

Install the following:
- Python at least version 3.11 from https://www.python.org/downloads/
- PyTorch CUDA-enabled from https://pytorch.org/get-started/locally/

Go to the folder and run this in the Command Prompt:
```
    	py -3.11 -m venv .venv
    	.venv\Scripts\activate
    	python -m pip install --upgrade pip
```

Install the libraries
```
pip install -r requirements.txt
```

Optional: you can verify your environment by running this:
```
.\.venv\Scripts\python.exe evaluation\check_environment.py
```

---
## training, evaluation, test

Optional: verify the code by training 1 epoch
```
.\.venv\Scripts\python.exe -u models\modeltrain.py --model efficientnet_b0 --epochs 1 --batch-size 4 --patience 5 --seed 42 --skip-test
```

Training each model one by one
```
.\.venv\Scripts\python.exe -u models\modeltrain.py --model resnet50 --epochs 25 --batch-size 8 --patience 5 --seed 42 --skip-test

.\.venv\Scripts\python.exe -u models\modeltrain.py --model efficientnet_b0 --epochs 25 --batch-size 8 --patience 5 --seed 42 --skip-test

.\.venv\Scripts\python.exe -u models\modeltrain.py --model densenet121 --epochs 25 --batch-size 8 --patience 5 --seed 42 --skip-test

.\.venv\Scripts\python.exe -u models\modeltrain.py --model convnext_tiny --epochs 25 --batch-size 8 --patience 5 --seed 42 --skip-test

.\.venv\Scripts\python.exe -u models\modeltrain.py --model yolo26n-cls --data dataset --epochs 25 --batch-size 8 --patience 5 --seed 42 --device 0 --skip-test
```

For Final Test Evaluation, remove "--skip-test" in the line above.

Per-model outputs in results/modelname/:
- test_metrics.json
- classification_report.json
- confusion_matrix.csv
- training_curves.png
- history.json

YOLO results are in runs/classify/yolo26n_cls_food49/.
