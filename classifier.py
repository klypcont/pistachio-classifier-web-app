import json
from pathlib import Path
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

class PistachioClassifier:
    """
    Изолированный класс классификатора фисташек.
    Отвечает за загрузку модели, предобработку изображения и расчёт предсказания.
    """
    def __init__(self, model_path="classifier_model.keras", classes_path="class_names.json", img_size=(128, 128)):
        self.model = load_model(model_path)
        self.img_size = img_size
        with open(classes_path, "r", encoding="utf-8") as f:
            self.classes = json.load(f)

    def predict(self, file_path):
        img = image.load_img(file_path, target_size=self.img_size)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)

        raw_preds = self.model.predict(img_array, verbose=0)[0]
        preds = np.asarray(raw_preds, dtype="float32").ravel()

        if len(self.classes) == 2 and preds.shape[0] == 1:
            prob_class_1 = float(preds[0])
            if prob_class_1 >= 0.5:
                class_idx = 1
                confidence = prob_class_1 * 100.0
            else:
                class_idx = 0
                confidence = (1.0 - prob_class_1) * 100.0
        else:
            class_idx = int(np.argmax(preds))
            confidence = float(preds[class_idx]) * 100.0

        label = self.classes[class_idx]
        return label, f"{confidence:.2f}%"
