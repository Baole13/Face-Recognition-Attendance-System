import csv
from src.database import connect

conn = connect()
cur = conn.cursor()

cur.execute("""
SELECT s.name, a.date, a.time
FROM attendance a
JOIN students s ON a.student_id = s.id
""")

rows = cur.fetchall()

with open("attendance_report.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Name", "Date", "Time"])
    writer.writerows(rows)

conn.close()
print("Xuất CSV thành công")
