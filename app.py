"""Streamlit web application for plant leaf disease inference and Grad-CAM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from pydantic import ValidationError
import streamlit as st
import torch

from src.data import DEFAULT_SYNTHETIC_CLASSES
from src.i18n import Translator
from src.models import build_model
from src.schemas import (
    DEFAULT_MAX_IMAGE_BYTES,
    ArchitectureName,
    validate_image_bytes,
    validate_safe_path,
)
from src.train import load_checkpoint_safely, predict_with_gradcam

_SMOKE_BENCHMARK_ROWS = [
    {
        "Architecture": "baseline_cnn",
        "Augmented": False,
        "Accuracy": 0.667,
        "Macro Precision": 0.500,
        "Macro Recall": 0.667,
        "Macro F1": 0.556,
        "Macro ROC-AUC": 1.000,
        "Test Samples": 9,
    },
    {
        "Architecture": "baseline_cnn",
        "Augmented": True,
        "Accuracy": 0.667,
        "Macro Precision": 0.500,
        "Macro Recall": 0.667,
        "Macro F1": 0.556,
        "Macro ROC-AUC": 1.000,
        "Test Samples": 9,
    },
    {
        "Architecture": "resnet18",
        "Augmented": False,
        "Accuracy": 0.333,
        "Macro Precision": 0.111,
        "Macro Recall": 0.333,
        "Macro F1": 0.167,
        "Macro ROC-AUC": 0.889,
        "Test Samples": 9,
    },
    {
        "Architecture": "resnet18",
        "Augmented": True,
        "Accuracy": 0.667,
        "Macro Precision": 0.500,
        "Macro Recall": 0.667,
        "Macro F1": 0.556,
        "Macro ROC-AUC": 0.907,
        "Test Samples": 9,
    },
]


def _inject_operate_css() -> None:
    """Apply subtle tabular-numeral and spacing refinements for Operate mode."""
    st.markdown(
        """
        <style>
        [data-testid="stMetricValue"] {
            font-variant-numeric: tabular-nums;
        }
        .block-container {
            padding-top: 2rem;
            max-width: 1120px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _generate_sample_leaf(class_name: str, image_size: int = 224) -> Image.Image:
    """Create a deterministic in-memory sample leaf for zero-friction testing."""
    rng = np.random.default_rng(42)
    canvas = np.full((image_size, image_size, 3), 228, dtype=np.uint8)
    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)
    margin = image_size // 8
    bbox = (margin, margin, image_size - margin, image_size - margin)

    if "Healthy" in class_name:
        fill_color = (34, 155, 52)
    elif "Early_Blight" in class_name:
        fill_color = (64, 134, 46)
    else:
        fill_color = (205, 190, 48)

    draw.ellipse(bbox, fill=fill_color)
    draw.line(
        [(image_size // 2, bbox[1]), (image_size // 2, bbox[3])],
        fill=(42, 92, 34),
        width=max(2, image_size // 32),
    )

    if "Early_Blight" in class_name:
        for _ in range(7):
            cx = int(rng.integers(bbox[0] + 18, bbox[2] - 18))
            cy = int(rng.integers(bbox[1] + 18, bbox[3] - 18))
            r = max(6, image_size // 18)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(85, 48, 28))
    elif "Yellow" in class_name:
        for _ in range(6):
            cx = int(rng.integers(bbox[0] + 18, bbox[2] - 18))
            cy = int(rng.integers(bbox[1] + 18, bbox[3] - 18))
            r = max(6, image_size // 16)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(238, 224, 64))
    return img


@st.cache_resource(show_spinner=False)
def _resolve_model(
    checkpoint_dir_str: str,
    device_str: str,
) -> tuple[torch.nn.Module, ArchitectureName, list[str], int, bool]:
    """Load a saved checkpoint or fall back to an untrained demo model."""
    device = torch.device(device_str)
    try:
        model, meta = load_checkpoint_safely(Path(checkpoint_dir_str), device)
        return (
            model,
            meta.architecture,
            list(meta.class_names),
            meta.image_size,
            False,
        )
    except FileNotFoundError:
        demo_model = build_model(
            architecture="resnet18",
            num_classes=len(DEFAULT_SYNTHETIC_CLASSES),
            pretrained=False,
        ).to(device)
        demo_model.eval()
        return (
            demo_model,
            "resnet18",
            list(DEFAULT_SYNTHETIC_CLASSES),
            224,
            True,
        )


def _load_evaluation_summary(checkpoint_dir: Path) -> dict[str, Any] | None:
    """Read optional evaluation block from checkpoint metadata.json."""
    meta_path = checkpoint_dir / "metadata.json"
    if not meta_path.is_file():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        evaluation = payload.get("evaluation")
        return evaluation if isinstance(evaluation, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _render_statistics_tab(
    tr: Translator,
    checkpoint_dir: Path,
    is_demo: bool,
) -> None:
    """Render checkpoint evaluation statistics or reference benchmark."""
    st.subheader(tr.t("stats_heading"))
    eval_data = None if is_demo else _load_evaluation_summary(checkpoint_dir)

    if eval_data is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", tr.pct(float(eval_data.get("accuracy", 0.0))))
        c2.metric("Macro F1", tr.dec(float(eval_data.get("macro_f1", 0.0))))
        c3.metric(
            "Weighted F1", tr.dec(float(eval_data.get("weighted_f1", 0.0)))
        )
        c4.metric("ECE (10-bin)", tr.dec(float(eval_data.get("ece", 0.0))))

        c5, c6, c7, _ = st.columns(4)
        auc_val = eval_data.get("macro_roc_auc")
        c5.metric(
            "Macro ROC-AUC",
            tr.dec(float(auc_val)) if auc_val is not None else "N/A",
        )
        c6.metric(
            "Brier Score", tr.dec(float(eval_data.get("brier_score", 0.0)))
        )
        c7.metric(
            "Mean Entropy (nats)",
            tr.dec(float(eval_data.get("mean_entropy", 0.0))),
        )

        per_f1 = eval_data.get("per_class_f1", {})
        per_sup = eval_data.get("per_class_support", {})
        if isinstance(per_f1, dict) and per_f1:
            rows = [
                {
                    "Class": name,
                    "F1": round(float(score), 4),
                    "Support": int(per_sup.get(name, 0)),
                }
                for name, score in per_f1.items()
            ]
            st.dataframe(
                pd.DataFrame(rows), use_container_width=True, hide_index=True
            )
    else:
        st.info(tr.t("stats_smoke_note"))
        st.dataframe(
            pd.DataFrame(_SMOKE_BENCHMARK_ROWS),
            use_container_width=True,
            hide_index=True,
        )

    cm_path = Path("docs/images/confusion_matrix_resnet18.png")
    cam_path = Path("docs/images/gradcam_sample.png")
    if cm_path.is_file() or cam_path.is_file():
        st.subheader(tr.t("stats_visuals_heading"))
        col_a, col_b = st.columns(2)
        if cm_path.is_file():
            col_a.image(str(cm_path), use_container_width=True)
        if cam_path.is_file():
            col_b.image(str(cam_path), use_container_width=True)


def main() -> None:
    """Render the Streamlit inference and Grad-CAM inspection UI."""
    st.set_page_config(page_title="Plant Disease Classifier", layout="wide")
    _inject_operate_css()

    locale_choice = st.sidebar.selectbox(
        "Language / Bahasa", options=("en", "id"), index=0
    )
    tr = Translator(locale=locale_choice)

    st.title(tr.t("app_title"))
    st.caption(tr.t("app_subtitle"))

    raw_dir = st.sidebar.text_input(
        tr.t("model_source_label"), value="artifacts/resnet18_aug"
    ).strip()
    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    if not raw_dir:
        st.error(tr.t("checkpoint_load_error"))
        return

    try:
        safe_dir = validate_safe_path(raw_dir, base_dir=Path.cwd())
        model, arch, class_names, image_size, is_demo = _resolve_model(
            str(safe_dir), device_str
        )
    except (
        ValueError,
        ValidationError,
        RuntimeError,
        KeyError,
        OSError,
        EOFError,
        TypeError,
    ):
        st.error(tr.t("checkpoint_load_error"))
        return

    if is_demo:
        st.warning(tr.t("demo_mode_banner"))
    else:
        st.info(
            tr.t("checkpoint_loaded", arch=arch, classes=len(class_names))
        )

    input_mode = st.sidebar.radio(
        tr.t("input_source_label"),
        options=("upload", "sample"),
        format_func=lambda k: (
            tr.t("input_source_upload")
            if k == "upload"
            else tr.t("input_source_sample")
        ),
    )

    tab_diagnose, tab_stats = st.tabs(
        [tr.t("tab_diagnose"), tr.t("tab_statistics")]
    )

    with tab_stats:
        _render_statistics_tab(tr, safe_dir, is_demo)

    with tab_diagnose:
        image: Image.Image | None = None
        if input_mode == "sample":
            chosen = st.sidebar.selectbox(
                tr.t("sample_class_label"), options=class_names
            )
            image = _generate_sample_leaf(chosen, image_size=image_size)
        else:
            uploaded = st.file_uploader(
                tr.t("upload_label"), type=["jpg", "jpeg", "png", "webp"]
            )
            if uploaded is None:
                st.info(tr.t("empty_upload_hint"))
                return
            if uploaded.size > DEFAULT_MAX_IMAGE_BYTES:
                st.error(
                    tr.t(
                        "invalid_image_error",
                        err=(
                            f"Image exceeds maximum allowed size of "
                            f"{DEFAULT_MAX_IMAGE_BYTES} bytes."
                        ),
                    )
                )
                return
            try:
                image = validate_image_bytes(uploaded.getvalue())
            except ValueError as exc:
                st.error(tr.t("invalid_image_error", err=str(exc)))
                return

        try:
            result, overlay = predict_with_gradcam(
                model=model,
                architecture=arch,
                image=image,
                class_names=class_names,
                image_size=image_size,
                device=torch.device(device_str),
            )
        except (ValueError, RuntimeError, TypeError):
            st.error(tr.t("inference_error"))
            return

        if result.low_confidence:
            st.warning(
                tr.t(
                    "low_confidence_warning",
                    prob=tr.pct(result.top_probability),
                )
            )

        st.subheader(tr.t("predictions_header"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(tr.t("metric_top_class"), result.top_label)
        m2.metric(
            tr.t("metric_confidence"), tr.pct(result.top_probability)
        )
        m3.metric(tr.t("metric_margin"), tr.pct(result.confidence_margin))
        m4.metric(
            tr.t("metric_entropy"), tr.pct(result.normalized_entropy)
        )

        prob_df = pd.DataFrame(
            {
                "Class": [item.label for item in result.predictions],
                "Probability": [item.probability for item in result.predictions],
            }
        ).set_index("Class")
        st.caption(tr.t("probability_chart_title"))
        st.bar_chart(prob_df, horizontal=True)

        col_left, col_right = st.columns(2)
        with col_left:
            st.image(
                image,
                caption=tr.t("original_image"),
                use_container_width=True,
            )
            if result.image_stats is not None:
                r, g, b = result.image_stats.mean_rgb
                st.caption(
                    tr.t(
                        "image_stats_caption",
                        w=result.image_stats.width,
                        h=result.image_stats.height,
                        r=r,
                        g=g,
                        b=b,
                    )
                )
        with col_right:
            st.image(
                overlay,
                caption=tr.t("gradcam_image"),
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
