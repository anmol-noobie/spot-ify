import sys
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from application.parking_detection import detect_image, parse_regions
from application.space_detection import DETECTION_THRESHOLD, detect_parking_spaces
from config import MANUAL_TEST_DIR, MODEL_PATH, SPACE_DETECTOR_PATH


st.set_page_config(page_title="Spot-ify", layout="wide")
st.title("Spot-ify")
st.subheader("Vision-Based Smart Parking Lot Occupancy and Space Vacancy Detection")
st.write("Classify configured parking spaces in an overhead image using the trained custom CNN.")

model_status = "Available" if MODEL_PATH.exists() else "Missing - train the CNN first"
st.caption(f"Model status: {model_status}")
space_detector_status = (
    "Available" if SPACE_DETECTOR_PATH.exists() else "Missing - run run.bat to train automatic space detection"
)
st.caption(f"Automatic space detection: {space_detector_status}")

source = st.radio("Image source", ["Upload an image", "Use manual test image"])
image_file = None
if source == "Upload an image":
    image_file = st.file_uploader("Choose a parking lot image", type=["jpg", "jpeg", "png", "bmp"])
else:
    MANUAL_TEST_DIR.mkdir(parents=True, exist_ok=True)
    manual_images = sorted([
        path for path in MANUAL_TEST_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ])
    if not manual_images:
        st.info("No images found in unused/manual_test_images.")
    else:
        selected_name = st.selectbox("Manual test image", [path.name for path in manual_images])
        image_file = next(path for path in manual_images if path.name == selected_name)

region_mode = st.radio(
    "Parking-space selection",
    ["Find spaces automatically", "Use region polygons"],
    help=(
        "Automatic detection works best on clear overhead images similar to PKLot. "
        "For other camera angles, use region polygons to specify the actual spaces."
    ),
)
space_threshold = DETECTION_THRESHOLD
use_tta = True
if region_mode == "Find spaces automatically":
    space_threshold = st.slider(
        "Minimum space-detection confidence",
        min_value=0.35,
        max_value=0.60,
        value=DETECTION_THRESHOLD,
        step=0.05,
        help=(
            "Lower values find more spaces but may add false detections. "
            "Higher values reduce false detections but may miss spaces."
        ),
    )
    use_tta = st.checkbox(
        "Adaptive multi-orientation detection (TTA)",
        value=True,
        help=(
            "Adds quarter-turn and extra-scale passes with duplicate merging when "
            "the upright pass finds suspiciously few spaces, which recovers rotated "
            "or very large photos. Upright lots use the single fast pass."
        ),
    )
region_file = None
region_text = ""
if region_mode == "Use region polygons":
    region_file = st.file_uploader("Upload parking region JSON", type=["json"])
    region_text = st.text_area(
        "Or paste parking regions as JSON",
        placeholder='{"regions":[{"name":"Space 1","points":[[20,20],[80,20],[80,70],[20,70]]}]}',
        help="Coordinates are pixel positions in the uploaded image. Each space needs at least three points.",
    )
template_path = PROJECT_ROOT / "application" / "regions_template.json"
st.download_button(
    "Download example region JSON",
    data=template_path.read_bytes(),
    file_name="parking_regions.json",
    mime="application/json",
)

if image_file is not None:
    if hasattr(image_file, "read"):
        image_bytes = image_file.read()
    else:
        image_bytes = Path(image_file).read_bytes()
    image_array = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    if image_array is None:
        st.error("The selected file is not a valid image.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.image(cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB), caption="Original image")
        if not MODEL_PATH.exists():
            st.error("The trained model is missing. Run the training command before detection.")
        else:
            try:
                if region_mode == "Find spaces automatically":
                    detections = detect_parking_spaces(
                        image_array,
                        SPACE_DETECTOR_PATH,
                        threshold=space_threshold,
                        use_tta="auto" if use_tta else False,
                    )
                    regions = [points for points, _ in detections]
                    if not regions:
                        st.error(
                            "No parking spaces were found. Automatic detection currently "
                            "works best with clear, overhead parking-lot images. Try region "
                            "polygons for this image."
                        )
                        st.stop()
                    st.info(
                        f"The detector proposed {len(regions)} space candidates "
                        f"(confidence >= {space_threshold:.2f})."
                    )
                    st.warning(
                        "Automatic outlines are estimates, especially for images from "
                        "other cameras. Check the boundaries; occupancy counts depend on "
                        "each outline matching one real space."
                    )
                else:
                    if region_file is None and not region_text.strip():
                        st.warning("Upload a region JSON or enter parking polygons to continue.")
                        st.stop()
                    region_data = (
                        json.loads(region_file.getvalue().decode("utf-8"))
                        if region_file is not None
                        else json.loads(region_text)
                    )
                    regions = parse_regions(region_data)
                result = detect_image(image_array, regions, MODEL_PATH)
                with col2:
                    st.image(
                        cv2.cvtColor(result["processed_image"], cv2.COLOR_BGR2RGB),
                        caption="Detected occupancy",
                    )
                metric1, metric2, metric3, metric4 = st.columns(4)
                total_label = (
                    "Space candidates"
                    if region_mode == "Find spaces automatically"
                    else "Configured spaces"
                )
                metric1.metric(total_label, result["total"])
                metric2.metric("Occupied", result["occupied"])
                metric3.metric("Vacant", result["vacant"])
                metric4.metric("Occupancy", f"{result['occupancy_percent']:.1f}%")
            except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
                st.error(str(error))
