# 🎯 Object Detection Using YOLOv3 and ESP32-CAM

A real-time **AI-based object detection system** using an **ESP32-CAM module, YOLOv3, OpenCV, and Python**.

The ESP32-CAM captures images and provides them through an HTTP camera stream. A Python application running on a computer receives the images and uses the YOLOv3 deep learning model to detect and identify objects in real time.

## 📌 Project Overview

The ESP32-CAM is a compact camera module based on the ESP32 microcontroller. It can capture images and stream them over Wi-Fi.

In this project, the ESP32-CAM acts as the **image acquisition device**, while the computer performs the computationally intensive object detection using **YOLOv3 and OpenCV**.

The detected objects are displayed with:

* Bounding boxes
* Object names
* Confidence percentage

The project demonstrates how an embedded camera can be combined with deep learning and computer vision for real-time object detection.

## 🎯 Objectives

* Capture images using the ESP32-CAM.
* Stream camera images over Wi-Fi.
* Receive the camera stream using Python.
* Detect objects using YOLOv3.
* Display detected objects with bounding boxes.
* Display the confidence level of each detection.
* Demonstrate an IoT + AI computer vision system.

## 🧠 Technologies Used

| Technology  | Purpose                                |
| ----------- | -------------------------------------- |
| ESP32-CAM   | Image capture and Wi-Fi streaming      |
| Python      | Main processing program                |
| OpenCV      | Image processing and YOLO inference    |
| YOLOv3      | Object detection                       |
| NumPy       | Numerical and image data processing    |
| Arduino IDE | ESP32-CAM programming                  |
| HTTP        | Communication between ESP32-CAM and PC |

## 🔧 Hardware Requirements

* ESP32-CAM module
* USB-to-TTL / FTDI programmer
* Computer or laptop
* USB cable
* Wi-Fi network
* 5V power supply

## 💻 Software Requirements

* Arduino IDE
* Python 3.x
* OpenCV
* NumPy

Install the Python dependencies:

```bash
pip install opencv-python numpy
```

## 📂 Project Structure

```text
object-detection-using-yolov3-and-esp32-cam-module/
│
├── arduino_serial.py
├── classificationofimages.py
├── videostreaming.py
│
├── coco.names
├── yolov3.cfg
├── yolov3.weights
│
└── README.md
```

> **Note:** `yolov3.weights` is required by the Python detection program. Make sure the file is placed in the same directory as `yolov3.cfg`.

## ⚙️ System Architecture

```text
              ┌─────────────────────┐
              │     ESP32-CAM       │
              │                     │
              │  Camera Module      │
              └──────────┬──────────┘
                         │
                         │ Wi-Fi
                         ▼
              ┌─────────────────────┐
              │    HTTP Image       │
              │      Stream         │
              └──────────┬──────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │      Python +       │
              │      OpenCV         │
              └──────────┬──────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │       YOLOv3        │
              │   Object Detection  │
              └──────────┬──────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │ Detected Object +   │
              │ Confidence + Box    │
              └─────────────────────┘
```

## 🔄 Working Principle

The system works in the following sequence:

1. The ESP32-CAM captures an image.
2. The ESP32-CAM provides the image through its Wi-Fi camera stream.
3. Python connects to the ESP32-CAM using its IP address.
4. The image is downloaded from the camera.
5. OpenCV decodes the received image.
6. The image is converted into a YOLO-compatible input blob.
7. YOLOv3 processes the image.
8. Objects are detected using the YOLOv3 network.
9. Non-Maximum Suppression removes overlapping detections.
10. The detected object's name and confidence are obtained.
11. A bounding box is drawn around the detected object.
12. The final result is displayed on the computer.

The current implementation uses a 320 × 320 YOLO input, a 0.5 confidence threshold, and a 0.5 NMS threshold.

## 🚀 Step-by-Step Procedure

### Step 1 — Set up the ESP32-CAM

Connect the ESP32-CAM to a USB-to-TTL/FTDI programmer.

For programming:

```text
FTDI TX  → ESP32-CAM RX
FTDI RX  → ESP32-CAM TX
FTDI GND → ESP32-CAM GND
FTDI 5V  → ESP32-CAM 5V
```

Connect GPIO0 to GND while uploading the program.

After uploading, disconnect GPIO0 from GND and reset the ESP32-CAM.

### Step 2 — Connect ESP32-CAM to Wi-Fi

Configure the ESP32-CAM with your Wi-Fi network.

After successful connection, note the IP address assigned to the ESP32-CAM.

For example:

```text
192.168.225.152
```

### Step 3 — Configure the Camera URL

The Python program uses an HTTP camera URL.

In the current project, the URL is:

```python
url = 'http://192.168.225.152/cam-hi.jpg'
```

Replace the IP address with the IP address of your ESP32-CAM.

For example:

```python
url = 'http://YOUR_ESP32_CAM_IP/cam-hi.jpg'
```

### Step 4 — Download YOLOv3 Model Files

The project requires:

```text
yolov3.cfg
yolov3.weights
coco.names
```

The configuration file and class-name file are already present in your repository. The weights file must also be available locally because your code loads it using OpenCV's Darknet interface.

Keep all three files together:

```text
project/
│
├── yolov3.cfg
├── yolov3.weights
└── coco.names
```

### Step 5 — Install Python Libraries

Open Command Prompt or PowerShell inside the project directory:

```bash
pip install opencv-python
pip install numpy
```

Or install both together:

```bash
pip install opencv-python numpy
```

### Step 6 — Test ESP32-CAM Streaming

First run:

```bash
python videostreaming.py
```

The program connects to the ESP32-CAM URL and continuously receives images. The current script displays the camera stream in an OpenCV window and exits when `q` is pressed.

### Step 7 — Run Object Detection

Run:

```bash
python classificationofimages.py
```

The program loads:

```python
modelConfig = 'yolov3.cfg'
modelWeights = 'yolov3.weights'
classesfile = 'coco.names'
```

and initializes YOLOv3 through OpenCV's DNN module.

### Step 8 — Capture Image From ESP32-CAM

The Python program continuously requests images from:

```text
http://ESP32-CAM-IP/cam-hi.jpg
```

The received JPEG data is converted into an OpenCV image.

### Step 9 — Preprocess the Image

The image is converted into a YOLO input blob.

The current implementation uses:

```text
Input size: 320 × 320
Scale: 1/255
```

This prepares the image for YOLOv3 inference.

### Step 10 — Perform YOLOv3 Detection

YOLOv3 analyzes the image and predicts:

* Object location
* Object class
* Confidence score

The program checks detections against the configured confidence threshold.

### Step 11 — Apply Non-Maximum Suppression

Multiple bounding boxes can sometimes be generated for the same object.

Non-Maximum Suppression (NMS) is used to remove unnecessary overlapping detections.

The current code uses:

```text
Confidence threshold = 0.5
NMS threshold = 0.5
```

### Step 12 — Display the Detection

The program draws a bounding box around each detected object and displays:

```text
OBJECT NAME
CONFIDENCE %
```

For example:

```text
┌────────────────────────────┐
│                            │
│        PERSON 91%          │
│                            │
└────────────────────────────┘
```

The detection labels are obtained from `coco.names`.

## 🧩 Main Files

### `videostreaming.py`

Used to test and display the ESP32-CAM image stream.

It connects to the camera's HTTP URL and displays the received frames using OpenCV.

### `classificationofimages.py`

Main object detection program.

It:

* Connects to ESP32-CAM
* Receives images
* Loads YOLOv3
* Performs object detection
* Applies NMS
* Draws bounding boxes
* Displays object names and confidence values

### `arduino_serial.py`

Provides serial communication functionality between the Python application and an Arduino/ESP-based device.

### `coco.names`

Contains the object class names used by the YOLOv3 model.

### `yolov3.cfg`

Contains the YOLOv3 network configuration.

### `yolov3.weights`

Contains the trained YOLOv3 model weights.

## 📊 Detection Pipeline

```text
ESP32-CAM
    ↓
Image Capture
    ↓
Wi-Fi / HTTP
    ↓
Python
    ↓
OpenCV
    ↓
Image Preprocessing
    ↓
YOLOv3
    ↓
Object Detection
    ↓
Confidence Filtering
    ↓
Non-Maximum Suppression
    ↓
Bounding Box
    ↓
Object Name + Confidence
    ↓
Display Output
```

## ✨ Features

* Real-time image acquisition using ESP32-CAM
* Wireless camera streaming
* YOLOv3 object detection
* OpenCV-based image processing
* Bounding box visualization
* Object classification
* Confidence score display
* Low-cost embedded vision system

## 🌍 Applications

* Smart surveillance
* IoT-based monitoring
* Smart home systems
* Industrial monitoring
* Security systems
* Traffic monitoring
* Object recognition
* Educational AI projects
* Embedded computer vision

## ⚠️ Limitations

* YOLOv3 inference is performed on the computer rather than directly on the ESP32-CAM.
* Detection performance depends on the computer's processing capability.
* Camera performance depends on Wi-Fi connection quality.
* Detection accuracy depends on the pretrained YOLOv3 model and image quality.
* The ESP32-CAM must be reachable from the computer over the network.

## 🔮 Future Improvements

* Train YOLOv3 on a custom dataset.
* Add custom object categories.
* Improve detection accuracy.
* Optimize the model for faster inference.
* Add a web dashboard.
* Add IoT alerts and notifications.
* Store detection results in a database.
* Add object counting.
* Add image/video recording.
* Integrate sensors with the ESP32-CAM.
* Deploy a lightweight model on an edge-AI capable ESP device.

## 📚 Learning Outcomes

Through this project, the following concepts can be learned:

* ESP32-CAM programming
* Wi-Fi image streaming
* HTTP communication
* Python programming
* OpenCV
* YOLO object detection
* Deep learning inference
* Image preprocessing
* Non-Maximum Suppression
* Bounding-box detection
* Embedded AI and IoT integration

## 👨‍💻 Author

**Sai Kiran**

GitHub:
https://github.com/sai-1186

## 📜 License

This project is intended for educational and research purposes.
