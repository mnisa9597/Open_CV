import cv2
from datetime import datetime
import os

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Камера жок')
    exit()

filter_option = 'Оригинал'

print("Камера включена")
print("Нажми:")
print("1 - Оригинал")
print("2 - Ч/Б")
print("3 - Размытие")
print("4 - Контур")
print("s - Снимок экрана")
print("q - Выход")

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_fps = float(cap.get(cv2.CAP_PROP_FPS))


if frame_fps == 0.0:
    frame_fps = 30.0

video_record = 'Video'
os.makedirs(video_record, exist_ok=True)

screen_record = 'Screen'
os.makedirs(screen_record, exist_ok=True)

counter = 1

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
data = datetime.now().strftime('%Y-%m-%d %H-%M-%S')
record = f'{video_record}/{data}.mp4'
out = cv2.VideoWriter(record, fourcc, frame_fps, (frame_width, frame_height))


while True:
    ret, frame = cap.read()
    if not ret:
        print('Кадр жок')


    cv2.putText(frame, 'Hello', (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 0), 1)

    format_date = datetime.now().strftime('%d-%m-%Y')
    cv2.putText(frame, f'date: {format_date}', (400, 470), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 0)

    format_time = datetime.now().strftime('%H:%M:%S')
    cv2.putText(frame, f'{format_time}', (550, 470), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 0)

    if filter_option == 'Ч/Б':
        filter_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        filter_frame = cv2.cvtColor(filter_frame, cv2.COLOR_GRAY2BGR)

    elif filter_option == 'Размытие':
        filter_frame = cv2.GaussianBlur(frame, (35, 35), 0)

    elif filter_option == 'Контур':
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        filter_frame = cv2.cvtColor(cv2.Canny(gray, 50, 50), cv2.COLOR_GRAY2BGR)

    else:
        filter_frame = frame


    cv2.imshow('Видео', filter_frame)
    out.write(frame)

    key = cv2.waitKey(1) & 0xff
    if key == ord('q'):
        break

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == ord('1'):
        filter_option = 'Оригинал'

    if key == ord('2'):
        filter_option = 'Ч/Б'

    if key == ord('3'):
        filter_option = 'Размытие'

    if key == ord('4'):
        filter_option = 'Контур'

    if key == ord('s'):
        screen = f'{screen_record}/saved_image{counter}.jpg'
        cv2.imwrite(screen, frame)
        counter += 1
        print(f'Screen {counter} saved successfully!')


cap.release()
out.release()
cv2.destroyAllWindows()