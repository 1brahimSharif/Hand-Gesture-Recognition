# Hand Gesture Recognition

A deep-learning project that classifies ten hand gestures from grayscale images and recognizes gestures through a live webcam feed.

The repository includes a TensorFlow/Keras convolutional neural network, notebooks for training and testing, and a pre-trained HDF5 model named `my_new_gesture_model.h5`. The model achieved 98.91% validation accuracy during epoch 9 and 98.55% validation accuracy after epoch 10.

## Features

- Recognizes ten different hand gestures
- Uses grayscale 64 x 64 pixel images
- Performs live classification through an OpenCV webcam window
- Displays the predicted gesture and confidence percentage
- Includes a pre-trained model that can be used without retraining
- Includes separate notebooks for training and inference

## Supported Gestures

| Class index | Gesture label | Description |
| --- | --- | --- |
| 0 | `01_palm` | Open palm |
| 1 | `02_l` | L-shaped hand |
| 2 | `03_fist` | Closed fist |
| 3 | `04_fist_moved` | Moved/alternate fist pose |
| 4 | `05_thumb` | Thumb gesture |
| 5 | `06_index` | Index finger gesture |
| 6 | `07_ok` | OK gesture |
| 7 | `08_palm_moved` | Moved/alternate palm pose |
| 8 | `09_c` | C-shaped hand |
| 9 | `10_down` | Downward-facing hand |

## How It Works

1. Images are loaded from labeled directories and converted to grayscale.
2. Images are resized to 64 x 64 pixels.
3. A CNN extracts edges and increasingly complex hand shapes.
4. Dense layers convert the extracted features into ten class probabilities.
5. The class with the highest softmax probability is returned as the prediction.

### Model Architecture

The model is a custom TensorFlow/Keras sequential CNN:

```text
Input: 64 x 64 x 1 grayscale image
Rescaling: [0, 255] -> [0, 1]
Conv2D: 32 filters, 3 x 3 kernel, ReLU
MaxPooling2D: 2 x 2
Conv2D: 64 filters, 3 x 3 kernel, ReLU
MaxPooling2D: 2 x 2
Flatten
Dense: 4096 units, ReLU
Dense: 512 units, ReLU
Dense: 64 units, ReLU
Dense: 10 units, Softmax
```

The trained model contains 53,534,282 parameters.

## Training Results

The notebook trained the model for ten epochs using Adam and sparse categorical cross-entropy. The recorded training run used 3,309 training images and 827 validation images, for a total of 4,136 images across ten classes.

| Epoch | Training accuracy | Validation accuracy |
| --- | ---: | ---: |
| 1 | 52.12% | 81.36% |
| 2 | 86.90% | 84.02% |
| 3 | 94.07% | 94.31% |
| 4 | 96.28% | 95.52% |
| 5 | 97.22% | 96.85% |
| 6 | 98.46% | 96.97% |
| 7 | 99.00% | 98.67% |
| 8 | 99.18% | 98.31% |
| 9 | 99.52% | 98.91% |
| 10 | 99.67% | 98.55% |

The final validation accuracy after epoch 10 was **98.55%**.

## Requirements

- Python 3.10 or 3.11 is recommended
- TensorFlow
- OpenCV
- NumPy
- Matplotlib
- Jupyter Notebook or JupyterLab
- A webcam for real-time recognition

Install the Python dependencies:

```bash
pip install tensorflow opencv-python numpy matplotlib jupyter
```

The notebooks use Keras APIs supplied by TensorFlow. TensorFlow GPU support on native Windows is limited for TensorFlow 2.11 and newer; CPU execution is sufficient for this project.

## Getting Started

Clone the repository and enter the project directory:

```bash
git clone https://github.com/1brahimSharif/Hand-Gesture-Recognition.git
cd Hand-Gesture-Recognition
```

Create and activate a virtual environment if desired:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies and launch Jupyter:

```bash
pip install tensorflow opencv-python numpy matplotlib jupyter
jupyter notebook
```

## Live Webcam Recognition

Run all cells in `realtime.ipynb`, or copy the notebook code into a Python script. The application will:

- Load `my_new_gesture_model.h5`
- Open the configured webcam
- Detect frames inside a green 300 x 300 capture region
- Resize and grayscale the region
- Predict the gesture
- Display the label and confidence
- Stop when `q` is pressed

The webcam currently uses:

```python
cap = cv2.VideoCapture(2)
```

If no webcam appears or the wrong camera opens, try camera index `0` or `1`:

```python
cap = cv2.VideoCapture(0)
```

Place the hand inside the green square for best results and ensure strong, even lighting.

## Using the Model for a Single Image

`Test.ipynb` demonstrates loading the trained model and predicting one image. The required preprocessing is:

```python
img = cv2.imread("path/to/image.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img = cv2.resize(img, (64, 64))
img = img.reshape(1, 64, 64, 1)
```

```python
predictions = model.predict(img)
gesture = class_names[np.argmax(predictions)]
confidence = np.max(predictions) * 100
```

Do not use `/255.0` in the realtime or test preprocessing code. The loaded model already contains a `Rescaling(1./255)` layer.

## Retraining the Model

Open `gesture-training.ipynb` to train the model from a dataset.

The notebook expects a directory containing one subdirectory per gesture:

```text
dataset/
├── 01_palm/
├── 02_l/
├── 03_fist/
├── 04_fist_moved/
├── 05_thumb/
├── 06_index/
├── 07_ok/
├── 08_palm_moved/
├── 09_c/
└── 10_down/
```

Update `data_dir` in the notebook to point to the local dataset:

```python
data_dir = r"/path/to/dataset"
```

The notebook:

- Reads 64 x 64 grayscale images
- Uses an 80/20 random split with seed `123`
- Batches the data in groups of 32
- Trains for ten epochs
- Saves the result as `my_new_gesture_model.h5`

The dataset is not included in this repository, and the notebook also contains an original Windows-specific example path that should be replaced before retraining on another machine.

## Repository Structure

```text
.
├── README.md                         # Project documentation
├── gesture-training.ipynb            # Dataset loading, CNN training, and model export
├── Test.ipynb                        # Loads the model and predicts a single image
├── realtime.ipynb                    # Webcam-based realtime gesture recognition
└── my_new_gesture_model.h5           # Pre-trained TensorFlow/Keras model
```

## Limitations

- Results depend on camera quality, lighting, background, and hand positioning.
- The model recognizes a fixed set of ten poses and cannot classify unknown gestures reliably.
- The capture region is hardcoded to a 300 x 300 pixel region in the displayed frame.
- The webcam device is configured for index `2`, which may differ across systems.
- The training dataset is not stored in the repository.
- The HDF5 model format is legacy; TensorFlow recommends `.keras` format for new exports.

## Troubleshooting

**The model does not load:** Run the notebook from the repository directory so relative paths resolve correctly, or provide the full path to `my_new_gesture_model.h5`.

**The webcam does not open:** Try a camera index of `0` or `1`, close applications that are using the camera, and verify that operating-system camera permissions are enabled.

**A low or unstable prediction:** Improve lighting, center the hand in the green box, keep a plain background, and move the hand closer to the camera.

**The training dataset is not found:** Download or prepare a dataset with the ten directory names listed above and update `data_dir` in `gesture-training.ipynb`.
