import os
from uuid import uuid4
from flask import Flask, render_template, request, redirect, url_for
from classifier import PistachioClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

MODEL_PATH = os.path.join(BASE_DIR, "classifier_model.keras")
CLASSES_PATH = os.path.join(BASE_DIR, "class_names.json")
classifier = PistachioClassifier(model_path=MODEL_PATH, classes_path=CLASSES_PATH, img_size=(128, 128))

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)
        file = request.files["file"]
        if not file or file.filename == "":
            return redirect(request.url)

        ext = os.path.splitext(file.filename)[1].lower() or ".jpg"
        safe_name = f"{uuid4().hex}{ext}"
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
        file.save(file_path)

        label, confidence = classifier.predict(file_path)
        return render_template("result.html", label=label, confidence=confidence, filename=safe_name)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
