import base64
from datetime import datetime
import os
from deepface import DeepFace
from flask import Flask, jsonify, render_template, request
import pandas as pd

app = Flask(__name__)

KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"

if not os.path.exists(ATTENDANCE_FILE):
  df = pd.DataFrame(columns=["Name", "Date", "Time"])
  df.to_csv(ATTENDANCE_FILE, index=False)


def mark_attendance(name):
  now = datetime.now()
  date_str = now.strftime("%Y-%m-%d")
  time_str = now.strftime("%H:%M:%S")

  df = pd.read_csv(ATTENDANCE_FILE)
  if not ((df["Name"] == name) & (df["Date"] == date_str)).any():
    new_entry = pd.DataFrame(
        [[name, date_str, time_str]], columns=["Name", "Date", "Time"]
    )
    df = pd.concat([df, new_entry], ignore_index=True)
    df.to_csv(ATTENDANCE_FILE, index=False)


@app.route("/")
def index():
  return render_template("index.html")


@app.route("/verify_face", methods=["POST"])
def verify_face():
  try:
    data = request.json["image"]
    image_data = base64.b64decode(data.split(",")[1])
    temp_path = "temp_frame.jpg"
    with open(temp_path, "wb") as f:
      f.write(image_data)

    results = DeepFace.find(
        img_path=temp_path,
        db_path=KNOWN_FACES_DIR,
        enforce_detection=False,
        silent=True,
    )
    if len(results) > 0 and not results[0].empty:
      matched_path = results[0].iloc[0]["identity"]
      name = os.path.splitext(os.path.basename(matched_path))[0]
      mark_attendance(name)
      return jsonify({"status": f"Verified: {name}"})
    else:
      return jsonify({"status": "Unknown Face"})
  except Exception as e:
    return jsonify({"status": f"Error: {str(e)}"})


@app.route("/get_attendance")
def get_attendance():
  if os.path.exists(ATTENDANCE_FILE):
    df = pd.read_csv(ATTENDANCE_FILE)
    return jsonify(df.to_dict(orient="records"))
  return jsonify([])


if __name__ == "__main__":
  app.run(debug=True)
