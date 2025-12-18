import cv2
import numpy as np
import urllib.request
import os
from typing import List

# optional integrations
USE_GEMINI = os.environ.get('USE_GEMINI', '0') == '1'  # set to '1' to enable
GEMINI_MODE = os.environ.get('GEMINI_MODE', 'mock')    # 'mock' or 'real'
SERIAL_PORT = os.environ.get('SERIAL_PORT', '')        # e.g. 'COM3' on Windows; empty -> mock
SERIAL_BAUD = int(os.environ.get('SERIAL_BAUD', '115200'))
try:
    if USE_GEMINI:
        from gemini_client import query_gemini
except Exception:
    query_gemini = None

try:
    if SERIAL_PORT is not None:
        from arduino_serial import SerialSender
except Exception:
    SerialSender = None

# ESP32-CAM URL
url = 'http://192.168.225.152/cam-hi.jpg'

# YOLO settings
whT = 320
confThreshold = 0.5
nmsThreshold = 0.5

# Load class names
classesfile = 'coco.names'

with open(classesfile, 'rt') as f:
    classNames = f.read().rstrip('\n').split('\n')

# Load YOLO model
modelConfig = 'yolov3.cfg'
modelWeights = 'yolov3.weights'
net = cv2.dnn.readNetFromDarknet(modelConfig, modelWeights)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)


def to_int_list(x):
    """Robustly convert various OpenCV return types into a flat list of ints."""
    if x is None:
        return []
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return []
        return [int(i) for i in x.flatten()]
    if isinstance(x, (list, tuple)):
        out = []
        for item in x:
            if isinstance(item, (list, tuple, np.ndarray)):
                arr = np.array(item).flatten()
                for y in arr:
                    out.append(int(y))
            else:
                out.append(int(item))
        return out
    try:
        return [int(x)]
    except Exception:
        return []


def findObject(outputs, im):
    hT, wT, cT = im.shape
    bbox = []
    classIds = []
    confs = []

    # parse detections
    for output in outputs:
        for det in output:
            scores = det[5:]
            classId = int(np.argmax(scores))
            confidence = float(scores[classId])
            if confidence > confThreshold:
                w = int(det[2] * wT)
                h = int(det[3] * hT)
                x = int((det[0] * wT) - w / 2)
                y = int((det[1] * hT) - h / 2)
                bbox.append([x, y, w, h])
                classIds.append(classId)
                confs.append(confidence)

    if len(bbox) == 0:
        return

    # NMS (robust parsing of return type)
    indices = cv2.dnn.NMSBoxes(bbox, confs, confThreshold, nmsThreshold)
    idxs = to_int_list(indices)
    # debug line you can uncomment:
    # print('raw indices:', indices, 'parsed:', idxs)

    # draw detections
    detections = []
    for i in idxs:
        if i < 0 or i >= len(bbox):
            continue
        x, y, w, h = bbox[i]
        label = classNames[classIds[i]] if classIds[i] < len(classNames) else str(classIds[i])
        detections.append(label)
        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 255), 2)
        cv2.putText(im, f'{label.upper()} {int(confs[i] * 100)}%', (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    return detections


while True:
    try:
        # fetch image from ESP32-CAM
        resp = urllib.request.urlopen(url, timeout=5)
        imgnp = np.array(bytearray(resp.read()), dtype=np.uint8)
        im = cv2.imdecode(imgnp, cv2.IMREAD_COLOR)
        if im is None:
            print('Failed to decode image from the camera.')
            continue

        # forward pass
        blob = cv2.dnn.blobFromImage(im, 1 / 255, (whT, whT), [0, 0, 0], 1, crop=False)
        net.setInput(blob)
        layernames = net.getLayerNames()
        out_layers = to_int_list(net.getUnconnectedOutLayers())   # robust parsing
        outputNames = [layernames[i - 1] for i in out_layers]
        outputs = net.forward(outputNames)

        detections = findObject(outputs, im)
        if detections is None:
            detections = []

        # If Gemini integration enabled, query and send to Arduino
        if USE_GEMINI and query_gemini is not None:
            try:
                action = query_gemini(detections, mode=GEMINI_MODE)
            except Exception as e:
                print('Gemini query failed:', e)
                action = None

            if action:
                # initialize serial sender lazily
                try:
                    port = SERIAL_PORT if SERIAL_PORT != '' else None
                    if SerialSender is not None:
                        sender = SerialSender(port=port, baud=SERIAL_BAUD)
                        sender.send(action)
                        sender.close()
                    else:
                        print('[SERIAL] SerialSender not available; action:', action)
                except Exception as e:
                    print('Failed to send serial action:', e)

        cv2.imshow('ESP32-CAM Detection', im)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    except Exception as e:
        print('Error grabbing/processing frame:', e)
        # continue loop; keeps trying to reconnect
        continue

cv2.destroyAllWindows()