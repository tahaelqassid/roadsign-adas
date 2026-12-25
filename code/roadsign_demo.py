"""RoadSign demo: detect and recognise traffic signs on any photo.

Put this file in the same folder as yolo_best.pt and sign_cnn.pt, then:
    python roadsign_demo.py photo.jpg          -> saves photo_result.jpg + photo_result.json
    python roadsign_demo.py                    -> opens the web app (Gradio) in your browser
"""
import sys, json, time, os
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from ultralytics import YOLO

CONF = 0.40        # detection confidence threshold
NMS_IOU = 0.5      # NMS threshold
IMG = 32           # classifier input size
HERE = os.path.dirname(os.path.abspath(__file__))

CLASS_NAMES = ["Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60", "Speed limit 70",
    "Speed limit 80", "End of speed limit 80", "Speed limit 100", "Speed limit 120", "No passing",
    "No passing >3.5t", "Right-of-way at intersection", "Priority road", "Yield", "Stop", "No vehicles",
    "Vehicles >3.5t prohibited", "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road", "Road narrows right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing", "End of all limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing", "End of no passing >3.5t"]


class SignCNN(nn.Module):                      # same CNN as in the notebook
    def __init__(self, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 43)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = self.drop(F.relu(self.fc1(self.drop(x))))
        return self.fc2(x)


yolo = YOLO(os.path.join(HERE, "yolo_best.pt"))
cnn = SignCNN()
cnn.load_state_dict(torch.load(os.path.join(HERE, "sign_cnn.pt"), map_location="cpu"))
cnn.eval()


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, scores, threshold):
    order = list(np.argsort(scores)[::-1]); keep = []
    while order:
        best = order.pop(0); keep.append(best)
        order = [i for i in order if iou(boxes[best], boxes[i]) <= threshold]
    return keep


def detect_and_classify(img):
    start = time.time()
    r = yolo.predict(img, conf=0.01, imgsz=1024, verbose=False, device="cpu")[0]
    boxes, scores = r.boxes.xyxy.numpy(), r.boxes.conf.numpy()
    boxes, scores = boxes[scores >= CONF], scores[scores >= CONF]
    keep = nms(boxes, scores, NMS_IOU)
    signs = []
    for (x1, y1, x2, y2), s in zip(boxes[keep], scores[keep]):
        mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        crop = img[int(max(0, y1 - my)):int(y2 + my), int(max(0, x1 - mx)):int(x2 + mx)]
        crop = cv2.cvtColor(cv2.resize(crop, (IMG, IMG)), cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            x = torch.tensor(crop[None]).permute(0, 3, 1, 2).float() / 255.0
            prob = cnn(x).softmax(1)[0].numpy()
        c = int(prob.argmax())
        signs.append({"box": [round(float(v), 1) for v in (x1, y1, x2, y2)], "class_id": c,
                      "class_name": CLASS_NAMES[c], "detection_score": round(float(s), 3),
                      "class_score": round(float(prob[c]), 3)})
    return {"number_of_signs": len(signs), "signs": signs, "time_ms": round((time.time() - start) * 1000, 1)}


def draw(img, result):
    img = img.copy()
    t = max(2, img.shape[1] // 500)
    for s in result["signs"]:
        x1, y1, x2, y2 = map(int, s["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), t)
        label = f"{s['class_name']} ({s['class_score']:.2f})"
        cv2.putText(img, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * t, (0, 255, 0), t)
    return img


if __name__ == "__main__":
    if len(sys.argv) > 1:                                   # command line
        path = sys.argv[1]
        img = cv2.imread(path)
        if img is None:
            sys.exit(f"Cannot read image: {path}")
        result = detect_and_classify(img)
        stem = os.path.splitext(path)[0]
        cv2.imwrite(stem + "_result.jpg", draw(img, result))
        json.dump(result, open(stem + "_result.json", "w"), indent=2)
        print(json.dumps(result, indent=2))
        print("saved:", stem + "_result.jpg")
    else:                                                   # web app
        import gradio as gr
        def app(image_rgb):
            img = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            r = detect_and_classify(img)
            return cv2.cvtColor(draw(img, r), cv2.COLOR_BGR2RGB), r
        gr.Interface(app, gr.Image(label="Road image"),
                     [gr.Image(label="Detected signs"), gr.JSON(label="JSON output")],
                     title="RoadSign - traffic sign detection and recognition").launch()
