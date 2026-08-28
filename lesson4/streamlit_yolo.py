import streamlit as st
import cv2
from ultralytics import YOLO


st.title('STREAMLIT WITH CV')
st.text('Это платформа каторый мы можем разпознать CV с Искуственным Интелектом')


st.sidebar.header('settings')
model_name = st.sidebar.selectbox(label='Выбери модель', options=['yolo11n.pt', 'yolo11s.pt', 'yolo26n.pt', 'yolov8n.pt'])
accuracy = st.sidebar.slider('Точность', 0.10, 0.90, 0.50, 0.05)
start_button = st.sidebar.button('Запустить')

picture_frame = st.image([])

model = YOLO(model_name)

if start_button:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Камера жок')
        exit()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print('Кадр жок')
            break

        result = model(frame, conf=accuracy)
        for i in result:
            for k in i.boxes:
                x, y, w, h = map(int, k.xyxy[0])

                cls = int(k.cls[0])
                conf = float(k.conf[0])
                label = model.names[cls]

                cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 1)
                cv2.putText(frame, f'{label}-{round(conf * 100)}', (x, y - 15), cv2.FONT_ITALIC,
                            0.8, (255, 255, 0), 1)

        new_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        picture_frame.image(new_frame)

    cap.release()
    st.info('Камера остоновленно')

else:
    st.error('Чтобы программа работал, нажмите на кнопку запустить')