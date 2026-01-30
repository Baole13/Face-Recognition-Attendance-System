
import mysql.connector

def connect():
    return mysql.connector.connect(
        host="localhost",
        user="face_user",
        password="face123",
        database="face_attendance"
    )
