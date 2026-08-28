import os
import datetime
import cv2
import time
from ultralytics import YOLO

model = YOLO("yolo26n.pt")


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print('Камера нету')
    exit()

classes = ['cup', 'dog', 'cat', 'car', 'person']

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1200)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1000)


frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_fps = float(cap.get(cv2.CAP_PROP_FPS))

if frame_fps == 0.0:
    frame_fps = 30.0


fourcc = cv2.VideoWriter_fourcc(*'mp4v')
save_dir = 'video'
image_dir = 'image'

date = datetime.datetime.now().strftime('%d_%m_%Y_%H_%M_%S')
os.makedirs(save_dir, exist_ok=True)
os.makedirs(image_dir, exist_ok=True)
out = cv2.VideoWriter(f'{save_dir}/video_{date}', fourcc, frame_fps, (frame_width, frame_height))


while True:
    start_fps = time.time()

    count_person = 0

    ret, frame = cap.read()
    if not ret:
        print('Кадр нету')
        break

    result = model(frame, conf=0.5)

    boxes = result[0].boxes

    for n in boxes:
        x, y, w, h = map(int, n.xyxy[0])

        cls = int(n.cls[0])
        label = model.names[cls]
        conf = float(n.conf[0])

        if label == 'person':
            count_person += 1

        if label not in classes:
            continue

        cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 1)
        cv2.putText(frame, f'{label}, {round(conf * 100, 2)}', (x, y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (128, 0, 0), 1)

        cv2.putText(frame, f'Persons:{count_person}', (10, 55),
                    cv2.FONT_HERSHEY_COMPLEX,
                    1, (0, 255, 255), 2)

        end_fps = time.time()
        fps = 1.0 / (end_fps - start_fps)
        cv2.putText(frame, f'FPS:{round(fps, 1)}', (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 1)

    cv2.imshow('Video With YOLO', frame)
    out.write(frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

    elif key == ord('s'):
        time_f = datetime.datetime.now().strftime('%d_%m_%Y_%H_%M_%S')
        filename = f"{image_dir}/screen_{time_f}.jpg"

        cv2.imwrite(filename, frame)

        print(f"Снимок сохранён: {filename}")

cap.release()
out.release()
cv2.destroyAllWindows()