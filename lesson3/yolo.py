import cv2
from ultralytics import YOLO

model = YOLO("yolo26n.pt")


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Камера жок')


while True:
    ret, frame = cap.read()
    if not ret:
        print('Кадр жок')
        break

    result = model(frame, stream=True, conf=0.5)

    for i in result:
        for k in i.boxes:
            x, y, w, h = map(int, k.xyxy[0])

            cls = int(k.cls[0])
            conf = float(k.conf[0])
            label = model.names[cls]

            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 255), 1)
            cv2.putText(frame, f"{label}- {round(conf * 100)}", (x, y - 15), cv2.FONT_HERSHEY_COMPLEX,
                        0.8, (255, 255, 0), 1)

    cv2.imshow('Frame with yolo', frame)

    if cv2.waitKey(1) & 0xff == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()