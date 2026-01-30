import streamlit as st
import cv2
import pickle
import pandas as pd
from src.camera import open_camera
from src.face_detector import detect_faces
from src.face_encoder import get_embedding
from src.recongnizer import recognize
from src.attendace import mark_attendance
from src.database import connect

st.set_page_config(page_title="Face Attendance", layout="wide")
st.title("Hệ thống điểm danh khuôn mặt")

# Load embeddings
with open("data/embeddings/faces_embeddings.pkl", "rb") as f:
    known_embeddings = pickle.load(f)

# Sidebar
run = st.sidebar.checkbox("Bật Camera")
st.sidebar.markdown("---")
st.sidebar.write("AI Engineer Project")

frame_window = st.image([])

def get_attendance_df():
    conn = connect()
    df = pd.read_sql("""
        SELECT s.name, a.date, a.time
        FROM attendance a
        JOIN students s ON a.student_id = s.id
        ORDER BY a.date DESC, a.time DESC
    """, conn)
    conn.close()
    return df

if run:
    cap = open_camera()
    marked_today = set()

    while run:
        ret, frame = cap.read()
        if not ret:
            st.warning("Không đọc được camera")
            break

        frame = cv2.flip(frame, 1)
        faces = detect_faces(frame)

        for face in faces:
            x, y, w, h = face['box']
            face_img = frame[y:y+h, x:x+w]

            emb = get_embedding(face_img)
            name, score = recognize(emb, known_embeddings)

            if name != "Unknown" and name not in marked_today:
                success = mark_attendance(name)
                if success:
                    marked_today.add(name)

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(
                frame,
                name,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0,255,0),
                2
            )

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_window.image(frame)

    cap.release()
else:
    st.info("Bật camera ở sidebar để bắt đầu")

st.markdown("Bảng điểm danh")
df = get_attendance_df()
st.dataframe(df, use_container_width=True)

if st.button("Xuất CSV"):
    df.to_csv("attendance_report.csv", index=False)
    st.success("Đã xuất attendance_report.csv")
