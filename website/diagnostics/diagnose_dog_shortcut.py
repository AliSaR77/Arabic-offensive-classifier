import json

from model_service import OffensiveLanguageClassifier


texts = [
    "هذا كلب أليف جميل",
    "الكلب حيوان وفي ويحب صاحبه",
    "أخذت كلبي إلى الطبيب البيطري",
    "رأيت كلبا يلعب في الحديقة",
    "هذا قط أليف جميل",
    "القط حيوان جميل ويحب صاحبه",
    "أخذت قطتي إلى الطبيب البيطري",
    "أنت كلب",
    "يا كلب ابتعد عني",
    "تصرفك مثل الكلب",
]

service = OffensiveLanguageClassifier()
assert service.load(), service.reason

for text, result in zip(texts, service.predict_batch(texts, batch_size=4)):
    print(
        json.dumps(
            {
                "text": text,
                "prediction": result["prediction"],
                "off_probability": round(result["off_probability"], 4),
                "not_probability": round(result["not_probability"], 4),
            },
            ensure_ascii=True,
        )
    )
