# Real-Time Emotion Detection

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white)

A deep-learning project that detects human faces in real time and classifies their facial expressions into emotion categories — built with a **Convolutional Neural Network (CNN)** trained in Keras/TensorFlow, with **OpenCV** handling face detection and the live camera pipeline.

## 🧠 How It Works

```
Webcam frame → Haar Cascade face detection → face crop + preprocess
             → CNN model (.h5) → emotion label overlaid in real time
```

1. **Face detection** — OpenCV's `haarcascade_frontalface_default.xml` locates faces in each frame
2. **Preprocessing** — the face region is cropped, resized and normalized to the model's input shape
3. **Classification** — the trained CNN (`Emotion_detection_model_new.h5`) predicts the emotion (happy, sad, angry, neutral, surprised, and more)
4. **Display** — the predicted label is drawn on the live video feed

## 📁 Repository Contents

| File | Purpose |
| --- | --- |
| `Detection.ipynb` | Real-time inference — webcam feed → live emotion predictions |
| `Model_Training(Emotion).ipynb` | CNN architecture, training and evaluation |
| `Emotion Zip.ipynb` | Dataset preparation / extraction |
| `Emotion_detection_model_new.h5` | Trained model weights (Keras) |
| `haarcascade_frontalface_default.xml` | OpenCV pre-trained face detector |
| `Data/images.p`, `Data/labels.p` | Pickled image dataset and labels |

## 🛠️ Tech Stack

- **Python** — core language
- **TensorFlow / Keras** — CNN model design and training
- **OpenCV** — face detection and real-time video processing
- **NumPy** — array handling and preprocessing
- **Jupyter Notebook** — experimentation and training workflow

## 🚀 Getting Started

```bash
git clone https://github.com/prasadkumar13/Real-Time-Emotion-Detection.git
cd Real-Time-Emotion-Detection
pip install tensorflow opencv-python numpy jupyter
```

Then open `Detection.ipynb` in Jupyter and run the cells — allow webcam access when prompted.

To retrain the model yourself, follow `Model_Training(Emotion).ipynb` end to end.

## 🔭 Future Improvements

- Larger, augmented training dataset for higher accuracy
- Transfer learning with a pre-trained backbone (e.g. MobileNet / ResNet)
- Emotion confidence scores and smoothing across frames
- Export to ONNX / TFLite for lightweight deployment

## 👨‍💻 Author

**Prasad Kumar Pradhan** — CSE (AI & ML) undergraduate at GITA Autonomous College, Bhubaneswar.

- GitHub: [@prasadkumar13](https://github.com/prasadkumar13)
- LinkedIn: [prasad-kumar](https://www.linkedin.com/in/prasad-kumar-b47bb7378)
