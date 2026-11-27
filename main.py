
import os
import cv2
import json
import base64
import urllib.request
import numpy as np
import mediapipe as mp

from mcp.server.fastmcp import FastMCP

mcp = FastMCP(
    "Advanced Facial Symmetry Analyzer",
    stateless_http=True
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/"
    "face_landmarker.task"
)

MODEL_PATH = "/tmp/face_landmarker.task"


def get_model():
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def analyze_frame(frame):
    model = get_model()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=model
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1
    )

    with mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    ) as detector:

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(image)

    if not result.face_landmarks:
        return None

    points = np.array([
        [p.x, p.y, p.z]
        for p in result.face_landmarks[0]
    ])

    # Approximate left-right geometric symmetry
    mirrored = points.copy()
    mirrored[:, 0] = 1 - mirrored[:, 0]

    distances = np.linalg.norm(
        points[:, :2] - mirrored[:, :2],
        axis=1
    )

    symmetry = max(
        0,
        min(100, 100 * (1 - np.mean(distances) / 0.5))
    )

    return {
        "landmark_count": len(points),
        "approximate_symmetry_score": round(
            float(symmetry), 2
        ),
        "nose_position": points[1, :2].tolist(),
        "chin_position": points[152, :2].tolist(),
        "left_mouth_corner": points[61, :2].tolist(),
        "right_mouth_corner": points[291, :2].tolist(),
        "left_eye_point": points[33, :2].tolist(),
        "right_eye_point": points[263, :2].tolist()
    }


@mcp.tool()
def analyze_face_image(image_base64: str) -> str:
    """Analyze facial landmarks and approximate symmetry in an image."""

    try:
        raw = base64.b64decode(image_base64)

        if len(raw) > 10 * 1024 * 1024:
            return "Image too large. Maximum size is 10 MB."

        array = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(array, cv2.IMREAD_COLOR)

        if frame is None:
            return "Invalid image."

        result = analyze_frame(frame)

        if result is None:
            return "No face detected. Try a clear front-facing image."

        return json.dumps(result, indent=2)

    except Exception as error:
        return f"Analysis error: {str(error)}"


@mcp.tool()
def analyze_face_video(video_base64: str) -> str:
    """Analyze facial landmarks across sampled video frames."""

    try:
        raw = base64.b64decode(video_base64)

        if len(raw) > 20 * 1024 * 1024:
            return "Video too large. Maximum size is 20 MB."

        import tempfile

        with tempfile.NamedTemporaryFile(
            suffix=".mp4"
        ) as video_file:

            video_file.write(raw)
            video_file.flush()

            cap = cv2.VideoCapture(video_file.name)

            results = []
            frame_number = 0

            while cap.isOpened() and len(results) < 20:
                success, frame = cap.read()

                if not success:
                    break

                if frame_number % 10 == 0:
                    result = analyze_frame(frame)

                    if result:
                        results.append(result)

                frame_number += 1

            cap.release()

        if not results:
            return "No face detected in video."

        scores = [
            item["approximate_symmetry_score"]
            for item in results
        ]

        return json.dumps({
            "frames_analyzed": len(results),
            "average_symmetry_score": round(
                float(np.mean(scores)), 2
            ),
            "minimum_score": round(float(min(scores)), 2),
            "maximum_score": round(float(max(scores)), 2),
            "frame_results": results
        }, indent=2)

    except Exception as error:
        return f"Video analysis error: {str(error)}"


if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000))
    )
  
