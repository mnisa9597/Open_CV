import cv2
from ultralytics import YOL
import time

model = YOLO("yolo26n.pt")

classes = ['person', 'cup', 'bottle', 'mouse', 'cell phone', 'dog']

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Камера жок')
    exit()

int(cap.set(cv2.CAP_PROP_FRAME_WIDTH, 988))
int(cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 688))

start_fps = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print('Кадр жок')
        break

    people = 0

    result = model(frame, stream=True, conf=0.4)

    for i in result:
        for k in i.boxes:
            x, y, w, h = map(int, k.xyxy[0])

            cls = int(k.cls[0])
            label = model.names[cls]

            if label not in classes:
                continue

            if label == 'person':
                people +=1

            conf = float(k.conf[0])

            cv2.rectangle(frame, (x, y), (w, h), (255, 255, 255), 1)

            cv2.putText(frame, label,
                        (x, y - 15), cv2.FONT_ITALIC,
                        1, (255, 155, 56), 1)

    cv2.putText(frame, f'People: {people}', (30, 20), cv2.FONT_HERSHEY_COMPLEX,
                0.8, (255, 155, 150), 1)

    end_fps = time.time()
    fps = 1.0 / (end_fps - start_fps)

    cv2.putText(frame, f'{round(fps * 100, 2)}', (30, 50), cv2.FONT_HERSHEY_COMPLEX,
                0.8, (0, 255, 0), 1)

    cv2.imshow('Frame with yolo', frame)

    if cv2.waitKey(1) & 0xff == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()