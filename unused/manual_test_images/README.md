# Manual Test Images

Place your own parking-lot image files in this folder to try them in the Streamlit app.

Rules:
- These images are only for manual application testing.
- Never use them for dataset preprocessing, training, validation or evaluation — the code never scans this folder.
- Do not mix them with the PKLot dataset.

To test an image:
1. Copy the image here.
2. Launch Spot-ify with `run.bat` and choose **Use manual test image**.
3. Either leave **Find spaces automatically** selected (the locator proposes outlines, which works best on overhead PKLot-style images), or choose **Use region polygons** and upload/paste coordinates for the exact spaces.

Automatic outlines are estimates. When they do not line up with the real bays, use region polygons so each outline matches exactly one space.
