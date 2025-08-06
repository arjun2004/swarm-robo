import cv2
import numpy as np
import urllib.request
import os
import ssl
import time


class YOLOHumanDetector:
    """
    YOLO-based human detection (more accurate but requires model download)
    """

    def __init__(self, confidence_threshold=0.5, nms_threshold=0.4):
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.net = None
        self.classes = []
        self.output_layers = []
        self.setup_yolo()

    def download_yolo_files(self):
        """Download YOLO model files if not present"""
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE

        files = {
            'yolov4-tiny.weights': 'https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights',
            'yolov4-tiny.cfg': 'https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg',
            'coco.names': 'https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names'
        }

        for filename, url in files.items():
            if not os.path.exists(filename) or os.path.getsize(filename) == 0:
                print(f"Downloading {filename}... (This may take a few minutes)")
                try:
                    req = urllib.request.Request(
                        url,
                        headers={'User-Agent': 'Mozilla/5.0'}
                    )
                    with urllib.request.urlopen(req, context=ssl_context) as response:
                        total_size = int(response.headers.get('Content-Length', 0))
                        with open(filename, 'wb') as out_file:
                            downloaded = 0
                            chunk_size = 8192
                            start_time = time.time()
                            while True:
                                chunk = response.read(chunk_size)
                                if not chunk:
                                    break
                                out_file.write(chunk)
                                downloaded += len(chunk)
                                if total_size > 0:
                                    percent = (downloaded / total_size) * 100
                                    elapsed = time.time() - start_time
                                    if elapsed > 0:
                                        speed = downloaded / elapsed / 1024 / 1024
                                        print(f"Downloaded {percent:.1f}% ({speed:.1f} MB/s)", end='\r')

                    final_size = os.path.getsize(filename)
                    print(f"\n{filename} downloaded successfully ({final_size:,} bytes)")

                    min_sizes = {
                        'yolov4-tiny.weights': 20_000_000,
                        'yolov4-tiny.cfg': 2000,
                        'coco.names': 500
                    }
                    if final_size < min_sizes.get(filename, 0):
                        print(f"WARNING: {filename} seems too small ({final_size} bytes)")
                        os.remove(filename)
                        raise Exception(f"{filename} download appears incomplete")

                except Exception as e:
                    print(f"Failed to download {filename}: {e}")
                    if os.path.exists(filename):
                        os.remove(filename)
                    return False
        return True

    def setup_yolo(self):
        """Initialize YOLO model"""
        try:
            if not self.download_yolo_files():
                raise Exception("Failed to download required YOLO files")

            required_files = ["yolov4-tiny.weights", "yolov4-tiny.cfg", "coco.names"]
            for file in required_files:
                if not os.path.exists(file):
                    raise Exception(f"{file} not found")
                size = os.path.getsize(file)
                if size == 0:
                    raise Exception(f"{file} is empty")
                print(f"✓ {file}: {size:,} bytes")

            print("Loading YOLO network...")
            self.net = cv2.dnn.readNet("yolov4-tiny.weights", "yolov4-tiny.cfg")

            # Check if CUDA is available
            build_info = cv2.getBuildInformation()
            if "CUDA: YES" in build_info:
                try:
                    self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                    print("✓ Using CUDA backend")
                except Exception as e:
                    print(f"CUDA backend failed: {e}")
                    self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    print("✓ Using CPU backend")
            else:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                print("✓ Using CPU backend (CUDA not available)")

            with open("coco.names", "r") as f:
                self.classes = [line.strip() for line in f.readlines()]
            print(f"✓ Loaded {len(self.classes)} class names")

            layer_names = self.net.getLayerNames()
            unconnected_out_layers = self.net.getUnconnectedOutLayers()
            if unconnected_out_layers.ndim == 1:
                self.output_layers = [layer_names[i - 1] for i in unconnected_out_layers]
            else:
                self.output_layers = [layer_names[i[0] - 1] for i in unconnected_out_layers]

            print(f"✓ YOLO model loaded successfully")
            print(f"✓ OpenCV version: {cv2.__version__}")
            print(f"✓ Output layers: {self.output_layers}")

            if 'person' in self.classes:
                person_idx = self.classes.index('person')
                print(f"✓ Person class found at index: {person_idx}")
            else:
                raise Exception("Person class not found in COCO names")

        except Exception as e:
            print(f"✗ Error setting up YOLO: {e}")
            print("Falling back to HOG detector...")
            self.net = None
            self.setup_hog_fallback()

    def setup_hog_fallback(self):
        try:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            print("✓ HOG detector initialized as fallback")
        except Exception as e:
            print(f"✗ Failed to initialize HOG detector: {e}")
            raise Exception("Both YOLO and HOG initialization failed")

    def detect_humans_yolo(self, frame):
        if self.net is None:
            return []

        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)

        try:
            outputs = self.net.forward(self.output_layers)
        except Exception as e:
            print(f"Error in YOLO forward pass: {e}")
            return []

        boxes, confidences, class_ids = [], [], []
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if class_id == 0 and confidence > self.confidence_threshold:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    x = max(0, min(int(center_x - w / 2), width - 1))
                    y = max(0, min(int(center_y - h / 2), height - 1))
                    w = max(1, min(w, width - x))
                    h = max(1, min(h, height - y))
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        detections = []
        if len(boxes) > 0:
            try:
                indexes = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, self.nms_threshold)
                if len(indexes) > 0:
                    if isinstance(indexes, np.ndarray) and indexes.ndim == 2:
                        indexes = indexes.flatten()
                    elif isinstance(indexes, tuple):
                        indexes = list(indexes)
                    for i in indexes:
                        x, y, w, h = boxes[i]
                        detections.append({
                            'bbox': (x, y, w, h),
                            'confidence': confidences[i],
                            'center': (x + w // 2, y + h // 2)
                        })
            except Exception as e:
                print(f"Error in NMS: {e}")

        return detections

    def detect_humans_hog(self, frame):
        if not hasattr(self, 'hog'):
            return []

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes, weights = self.hog.detectMultiScale(
                gray,
                winStride=(8, 8),
                padding=(32, 32),
                scale=1.05
            )
            detections = []
            for i, (x, y, w, h) in enumerate(boxes):
                if weights[i] > self.confidence_threshold:
                    detections.append({
                        'bbox': (x, y, w, h),
                        'confidence': float(weights[i]),
                        'center': (x + w // 2, y + h // 2)
                    })
            return detections
        except Exception as e:
            print(f"Error in HOG detection: {e}")
            return []

    def detect_humans(self, frame):
        if frame is None or frame.size == 0:
            return False, [], frame

        if self.net is not None:
            detections = self.detect_humans_yolo(frame)
            method = "YOLO"
            color = (0, 255, 0)
        else:
            detections = self.detect_humans_hog(frame)
            method = "HOG"
            color = (255, 0, 0)

        processed_frame = frame.copy()
        for detection in detections:
            x, y, w, h = detection['bbox']
            confidence = detection['confidence']
            cv2.rectangle(processed_frame, (x, y), (x + w, y + h), color, 2)
            label = f'Person: {confidence:.2f}'
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(processed_frame, (x, y - label_size[1] - 10),
                          (x + label_size[0], y), color, -1)
            cv2.putText(processed_frame, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        status_text = f"{method} | Detections: {len(detections)} | Confidence: >{self.confidence_threshold}"
        cv2.rectangle(processed_frame, (5, 5), (len(status_text) * 10, 40), (0, 0, 0), -1)
        cv2.putText(processed_frame, status_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return len(detections) > 0, detections, processed_frame


if __name__ == "__main__":
    try:
        print("Initializing YOLO Human Detector...")
        detector = YOLOHumanDetector(confidence_threshold=0.5)

        print("Opening camera...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open camera")
            exit()

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        print("Starting human detection. Press 'q' to quit, 's' to save frame.")
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture frame")
                break

            frame_count += 1
            if frame_count % 3 == 0:
                human_found, detections, processed_frame = detector.detect_humans(frame)
                if human_found:
                    print(f"Frame {frame_count}: Found {len(detections)} humans")
                display_frame = processed_frame
            else:
                display_frame = frame

            cv2.imshow('YOLO Human Detection', display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite(f'detection_frame_{frame_count}.jpg', display_frame)
                print(f"Saved detection_frame_{frame_count}.jpg")

    except KeyboardInterrupt:
        print("\nStopped by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        try:
            cap.release()
            cv2.destroyAllWindows()
        except:
            pass
        print("Cleanup completed")
