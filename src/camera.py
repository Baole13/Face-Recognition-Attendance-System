import cv2

def open_camera():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise Exception("Không mở được camera")

    return cap
