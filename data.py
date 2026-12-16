"""Tải và đọc bộ dữ liệu UIT-VSFC (phản hồi của sinh viên, tiếng Việt)."""
import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
LABELS = ["tiêu cực", "trung tính", "tích cực"]  # 0, 1, 2
FILES = {  # nguồn: huggingface.co/datasets/uitnlp/vietnamese_students_feedback
    "train": ("1nzak5OkrheRV1ltOGCXkT671bmjODLhP", "1ye-gOZIBqXdKOoi_YxvpT6FeRNmViPPv"),
    "validation": ("1sMJSR3oRfPc3fe1gK-V3W5F24tov_517", "1GiY1AOp41dLXIIkgES4422AuDwmbUseL"),
    "test": ("1aNMOeZZbNwSRkjyCWAGtNCMa3YrshR-n", "1vkQS5gI0is4ACU58-AbWusnemw7KZNfO"),
}


def _lines(split, kind, file_id):
    path = DATA_DIR / f"{split}_{kind}.txt"
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        url = f"https://drive.google.com/uc?id={file_id}&export=download"
        path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    return path.read_text(encoding="utf-8").splitlines()


def load(split):
    text_id, label_id = FILES[split]
    texts = _lines(split, "sentences", text_id)
    labels = [int(x) for x in _lines(split, "sentiments", label_id)]
    if len(texts) != len(labels):
        raise ValueError(f"{split}: {len(texts)} câu nhưng {len(labels)} nhãn")
    return pd.DataFrame({"text": texts, "label": labels})
