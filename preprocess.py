"""Tiền xử lý tiếng Việt."""
import re
import unicodedata

from pyvi import ViTokenizer


def clean(text):
    """Chuẩn hóa Unicode, chữ thường, bỏ khoảng trắng thừa.

    Cùng một chữ có dấu có thể được mã hóa theo hai cách (NFC, NFD);
    không chuẩn hóa thì mô hình coi chúng là hai từ khác nhau.
    """
    text = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def segment(text):
    """Tách từ: "sinh viên" -> "sinh_viên", để từ ghép là một đặc trưng."""
    return ViTokenizer.tokenize(clean(text))
