import mysql.connector
from datetime import datetime
from src.database import connect

def mark_attendance(name):
    conn = connect()
    cur = conn.cursor()

    today = datetime.now().date()
    now_time = datetime.now().time()

    cur.execute("SELECT id FROM students WHERE name=%s", (name,))
    row = cur.fetchone()

    if row:
        student_id = row[0]
    else:
        cur.execute("INSERT INTO students(name) VALUES (%s)", (name,))
        conn.commit()
        student_id = cur.lastrowid

    try:
        cur.execute(
            "INSERT INTO attendance(student_id, date, time) VALUES (%s, %s, %s)",
            (student_id, today, now_time)
        )
        conn.commit()
        print(f"Điểm danh: {name}")
        success = True
    except mysql.connector.errors.IntegrityError:
        success = False

    conn.close()
    return success
