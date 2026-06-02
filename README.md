# 🧠 Stress Detection using CNN (Facial Expressions)

A deep learning project that detects stress levels from facial expression images using Convolutional Neural Networks (CNN) built with TensorFlow/Keras.

---

## 📁 Project Structure

```
stress-detection-cnn/
├── data/
│   ├── raw/              ← Place raw dataset here
│   └── processed/        ← Preprocessed images (not_stressed/ | stressed/)
├── models/               ← Saved model checkpoints
├── notebooks/            ← Jupyter notebooks for exploration
├── results/              ← Evaluation plots & training logs
├── src/
│   ├── __init__.py
│   ├── model.py          ← CNN architecture definitions
│   ├── preprocess.py     ← Data loading & augmentation pipeline
│   └── utils.py          ← Callbacks, evaluation, plotting
├── tests/
│   ├── conftest.py
│   └── test_model.py     ← Unit tests (pytest)
├── train.py              ← Training entry point
├── evaluate.py           ← Evaluation entry point
├── predict.py            ← Inference (image / batch / webcam)
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/stress-detection-cnn.git
cd stress-detection-cnn
```

### 2. Create Virtual Environment & Install Dependencies

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

### 3. Prepare Your Dataset

Organize your dataset under `data/processed/` like this:

```
data/processed/
├── not_stressed/
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
└── stressed/
    ├── img001.jpg
    ├── img002.jpg
    └── ...
```

> **Recommended Datasets:**
> - [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) (map angry/fear/sad → stressed, happy/neutral → not stressed)
> - [AffectNet](http://mohammadmahoor.com/affectnet/)
> - [SFEW (Static Facial Expressions in the Wild)](https://cs.anu.edu.au/few/)

---

## 🏋️ Training

### Train Custom CNN (48×48 input)

```bash
python train.py \
    --data_dir data/processed \
    --model_type custom \
    --epochs 50 \
    --batch_size 32 \
    --lr 0.001
```

### Train with Transfer Learning (MobileNetV2)

```bash
python train.py \
    --data_dir data/processed \
    --model_type mobilenet \
    --epochs 30 \
    --batch_size 32 \
    --fine_tune
```

### Train with Transfer Learning (ResNet50V2)

```bash
python train.py \
    --data_dir data/processed \
    --model_type resnet \
    --epochs 30 \
    --batch_size 16 \
    --fine_tune
```

**Training Arguments:**

| Argument       | Default           | Description                             |
|----------------|-------------------|-----------------------------------------|
| `--data_dir`   | `data/processed`  | Path to dataset root                    |
| `--model_type` | `custom`          | `custom`, `mobilenet`, or `resnet`      |
| `--epochs`     | `50`              | Number of training epochs               |
| `--batch_size` | `32`              | Batch size                              |
| `--lr`         | `0.001`           | Learning rate                           |
| `--fine_tune`  | `False`           | Enable fine-tuning (transfer only)      |
| `--output_dir` | `models`          | Directory to save trained model         |

---

## 📊 Evaluation

```bash
python evaluate.py \
    --model models/stress_detector_custom.keras \
    --data_dir data/processed \
    --output_dir results
```

Generates:
- `results/confusion_matrix.png`
- `results/roc_curve.png`
- `results/pr_curve.png`
- Classification report printed to console

---

## 🔍 Inference

### Single Image
```bash
python predict.py --model models/stress_detector_custom.keras \
                  --mode image \
                  --input path/to/image.jpg
```

### Batch of Images
```bash
python predict.py --model models/stress_detector_custom.keras \
                  --mode batch \
                  --input path/to/folder/
```

### Live Webcam
```bash
python predict.py --model models/stress_detector_custom.keras \
                  --mode webcam
```

> Use `--size 224` when using a transfer learning model (mobilenet/resnet).

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 🏗️ Model Architectures

### Custom CNN
| Block | Layers | Output |
|-------|--------|--------|
| Block 1 | Conv2D × 2 + BN + MaxPool + Dropout | 24×24×32 |
| Block 2 | Conv2D × 2 + BN + MaxPool + Dropout | 12×12×64 |
| Block 3 | Conv2D × 2 + BN + MaxPool + Dropout | 6×6×128 |
| Head | Dense(256) + Dense(128) + Softmax | 2 |

### Transfer Models
- **MobileNetV2** — Lightweight, fast, ideal for real-time use
- **ResNet50V2** — Higher accuracy, heavier computational cost

---

## 📈 Results (Example)

| Model       | Test Accuracy | AUC   |
|-------------|---------------|-------|
| Custom CNN  | ~85%          | ~0.91 |
| MobileNetV2 | ~88%          | ~0.94 |
| ResNet50V2  | ~90%          | ~0.96 |

*Results vary by dataset quality and size.*

---

## 🔧 TensorBoard

```bash
tensorboard --logdir results/logs
```

---

## 📦 Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: Stress Detection CNN"
git branch -M main
git remote add origin https://github.com/<your-username>/stress-detection-cnn.git
git push -u origin main
```

---

## 📄 License

MIT License — feel free to use and modify.

---

## 🙏 Acknowledgements

- [TensorFlow / Keras](https://www.tensorflow.org/)
- [OpenCV](https://opencv.org/)
- [FER-2013 Dataset](https://www.kaggle.com/datasets/msambare/fer2013)
