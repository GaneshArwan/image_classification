"""Internationalization helpers powered by Babel."""

from __future__ import annotations

from babel import Locale
from babel.numbers import format_decimal, format_percent

from src.schemas import LocaleCode

_CATALOG: dict[LocaleCode, dict[str, str]] = {
    "en": {
        "app_title": "Plant Disease Image Classifier",
        "app_subtitle": (
            "Transfer learning inference with Grad-CAM visual attribution "
            "and uncertainty diagnostics."
        ),
        "tab_diagnose": "Leaf Diagnosis",
        "tab_statistics": "Evaluation & Statistics",
        "model_source_label": "Checkpoint directory",
        "input_source_label": "Image source",
        "input_source_upload": "Upload leaf photo",
        "input_source_sample": "Built-in sample leaf",
        "sample_class_label": "Sample class",
        "upload_label": "Upload a leaf image (JPG, PNG, WEBP, max 10 MB)",
        "empty_upload_hint": (
            "Upload a leaf image above or switch to Built-in sample leaf in "
            "the sidebar to inspect predictions and Grad-CAM attribution."
        ),
        "demo_mode_banner": (
            "No trained checkpoint found; running untrained demo weights. "
            "Train a model first for calibrated plant disease predictions."
        ),
        "checkpoint_loaded": "Loaded checkpoint: {arch} ({classes} classes).",
        "checkpoint_load_error": (
            "Unable to load checkpoint from the specified directory. "
            "Verify the directory path and checkpoint metadata."
        ),
        "inference_error": (
            "Inference failed for the uploaded image. "
            "Verify checkpoint compatibility and image integrity."
        ),
        "low_confidence_warning": (
            "Low confidence ({prob}): verify image lighting, leaf focus, "
            "or domain alignment before acting on this prediction."
        ),
        "predictions_header": "Top Predictions & Uncertainty",
        "metric_top_class": "Top Prediction",
        "metric_confidence": "Top Confidence",
        "metric_margin": "Top-2 Margin",
        "metric_entropy": "Normalized Entropy",
        "probability_chart_title": "Class Probability Distribution",
        "original_image": "Input Leaf Image",
        "gradcam_image": "Grad-CAM Attribution",
        "image_stats_caption": (
            "Resolution: {w}x{h} px | Mean RGB: ({r}, {g}, {b})"
        ),
        "stats_heading": "Model Evaluation & Calibration Statistics",
        "stats_smoke_note": (
            "No trained checkpoint evaluation found locally; showing the "
            "verified 3-class CPU synthetic smoke benchmark (37 train / 8 val / "
            "9 test)."
        ),
        "stats_visuals_heading": "Confusion Matrix & Grad-CAM Reference",
        "invalid_image_error": "Image rejected by validation guardrail: {err}",
        "train_start": (
            "Starting training: arch={arch}, augmented={aug}, epochs={epochs}, "
            "device={device}."
        ),
        "epoch_log": (
            "Epoch {epoch}/{epochs} | train_loss={train_loss} | "
            "val_loss={val_loss} | val_acc={val_acc}"
        ),
        "eval_summary": (
            "[{arch} | aug={aug}] Acc={acc}, MacroF1={f1}, WeightedF1={wf1}, "
            "AUC={auc}, ECE={ece}, Brier={brier}, Samples={samples}"
        ),
        "saved_artifacts": "Saved artifacts to {path}.",
    },
    "id": {
        "app_title": "Klasifikasi Penyakit Daun Tanaman",
        "app_subtitle": (
            "Inferensi transfer learning dengan visualisasi Grad-CAM dan "
            "diagnostik ketidakpastian."
        ),
        "tab_diagnose": "Diagnosa Daun",
        "tab_statistics": "Evaluasi & Statistik",
        "model_source_label": "Direktori checkpoint",
        "input_source_label": "Sumber gambar",
        "input_source_upload": "Unggah foto daun",
        "input_source_sample": "Sampel daun bawaan",
        "sample_class_label": "Kelas sampel",
        "upload_label": "Unggah gambar daun (JPG, PNG, WEBP, maks 10 MB)",
        "empty_upload_hint": (
            "Unggah gambar daun di atas atau pilih Sampel daun bawaan di "
            "sidebar untuk menguji prediksi dan Grad-CAM."
        ),
        "demo_mode_banner": (
            "Checkpoint terlatih tidak ditemukan; menjalankan bobot demo. "
            "Latih model terlebih dahulu untuk prediksi yang terkalibrasi."
        ),
        "checkpoint_loaded": "Checkpoint dimuat: {arch} ({classes} kelas).",
        "checkpoint_load_error": (
            "Gagal memuat checkpoint dari direktori tersebut. "
            "Periksa jalur direktori dan metadata checkpoint."
        ),
        "inference_error": (
            "Inferensi gagal untuk gambar yang diunggah. "
            "Periksa kecocokan checkpoint dan integritas gambar."
        ),
        "low_confidence_warning": (
            "Keyakinan rendah ({prob}): periksa pencahayaan, fokus daun, "
            "atau kecocokan domain sebelum mengambil tindakan."
        ),
        "predictions_header": "Prediksi Teratas & Ketidakpastian",
        "metric_top_class": "Prediksi Teratas",
        "metric_confidence": "Probabilitas Tertinggi",
        "metric_margin": "Selisih Top-1 vs Top-2",
        "metric_entropy": "Entropi Ternormalisasi",
        "probability_chart_title": "Distribusi Probabilitas Kelas",
        "original_image": "Gambar Daun Input",
        "gradcam_image": "Atribusi Grad-CAM",
        "image_stats_caption": (
            "Resolusi: {w}x{h} px | Rata-rata RGB: ({r}, {g}, {b})"
        ),
        "stats_heading": "Statistik Evaluasi & Kalibrasi Model",
        "stats_smoke_note": (
            "Evaluasi checkpoint terlatih belum tersedia secara lokal; "
            "menampilkan benchmark CPU sintetis 3-kelas terverifikasi "
            "(37 latih / 8 val / 9 uji)."
        ),
        "stats_visuals_heading": "Referensi Confusion Matrix & Grad-CAM",
        "invalid_image_error": "Gambar ditolak oleh validasi keamanan: {err}",
        "train_start": (
            "Memulai pelatihan: arch={arch}, augmentasi={aug}, "
            "epoch={epochs}, perangkat={device}."
        ),
        "epoch_log": (
            "Epoch {epoch}/{epochs} | train_loss={train_loss} | "
            "val_loss={val_loss} | val_acc={val_acc}"
        ),
        "eval_summary": (
            "[{arch} | aug={aug}] Akurasi={acc}, MacroF1={f1}, "
            "WeightedF1={wf1}, AUC={auc}, ECE={ece}, Brier={brier}, "
            "Sampel={samples}"
        ),
        "saved_artifacts": "Artefak disimpan ke {path}.",
    },
}


class Translator:
    """Locale-aware string and number formatter using Babel."""

    def __init__(self, locale: LocaleCode = "en") -> None:
        if locale not in _CATALOG:
            raise ValueError(f"Unsupported locale: {locale}")
        self.locale_code: LocaleCode = locale
        self.locale: Locale = Locale.parse(locale)
        self._messages = _CATALOG[locale]

    def t(self, key: str, **kwargs: object) -> str:
        """Translate a catalog key and format placeholders."""
        template = self._messages.get(key, _CATALOG["en"].get(key, key))
        return template.format(**kwargs) if kwargs else template

    def pct(self, value: float) -> str:
        """Format a [0, 1] ratio as a locale-aware percentage string."""
        return format_percent(value, format="#,##0.0%", locale=self.locale)

    def dec(self, value: float) -> str:
        """Format a decimal number with four fractional digits."""
        return format_decimal(value, format="#,##0.0000", locale=self.locale)
