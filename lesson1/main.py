import cv2
from datetime import datetime

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Камера жок')

while True:
    ret, image = cap.read()
    if not ret:
        print('Кадр жок')


    cv2.putText(image, 'Hello', (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 0), 1)

    format_date = datetime.now().strftime('%d-%m-%Y')
    cv2.putText(image, f'date: {format_date}', (400, 470), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 0)

    format_time = datetime.now().strftime('%H:%M:%S')
    cv2.putText(image, f'{format_time}', (550, 470), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 0)

    cv2.imshow('Видео', image)

    if cv2.waitKey(1) & 0xff == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()