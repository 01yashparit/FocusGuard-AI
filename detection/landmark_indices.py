"""Canonical MediaPipe Face Landmarker region and EAR landmark indices.

All indices are verified against
``mediapipe.tasks.python.vision.FaceLandmarksConnections`` (478-landmark model).
"""

# Full region index sets verified against MediaPipe FaceLandmarksConnections.
FACIAL_REGION_INDICES: dict[str, tuple[int, ...]] = {
    "left_eye": (
        249, 263, 362, 373, 374, 380, 381, 382,
        384, 385, 386, 387, 388, 390, 398, 466,
    ),
    "right_eye": (
        7, 33, 133, 144, 145, 153, 154, 155,
        157, 158, 159, 160, 161, 163, 173, 246,
    ),
    "left_eyebrow": (276, 282, 283, 285, 293, 295, 296, 300, 334, 336),
    "right_eyebrow": (46, 52, 53, 55, 63, 65, 66, 70, 105, 107),
    "nose": (
        1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98,
        115, 168, 195, 197, 220, 275, 278, 294, 326, 327, 344, 440,
    ),
    "mouth": (
        0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87,
        88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291,
        308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415,
    ),
    "face_outline": (
        10, 21, 54, 58, 67, 93, 103, 109, 127, 132, 136, 148,
        149, 150, 152, 162, 172, 176, 234, 251, 284, 288, 297, 323,
        332, 338, 356, 361, 365, 377, 378, 379, 389, 397, 400, 454,
    ),
}

# Ordered 6-point EAR subsets (P1, P2, P3, P4, P5, P6) for Soukupova & Cech EAR:
#   EAR = (d(P2, P6) + d(P3, P5)) / (2 * d(P1, P4))
#
# Left eye (subject's left, image-right before flip):
#   P1=362 (medial corner), P2=385 (upper medial), P3=387 (upper lateral),
#   P4=263 (lateral corner), P5=373 (lower lateral), P6=380 (lower medial).
LEFT_EYE_EAR_INDICES: tuple[int, int, int, int, int, int] = (
    362, 385, 387, 263, 373, 380,
)

# Right eye (subject's right, image-left before flip):
#   P1=33 (lateral corner), P2=160 (upper lateral), P3=158 (upper medial),
#   P4=133 (medial corner), P5=153 (lower medial), P6=144 (lower lateral).
RIGHT_EYE_EAR_INDICES: tuple[int, int, int, int, int, int] = (
    33, 160, 158, 133, 153, 144,
)

# Ordered face oval loop for lightweight OpenCV polyline visualization.
FACE_OUTLINE_LOOP: tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)

# Canonical 6-point facial reference landmarks for OpenCV solvePnP head pose:
#   nose_tip=1, chin=152, left_eye_outer=263, right_eye_outer=33,
#   left_mouth_corner=291, right_mouth_corner=61.
HEAD_POSE_LANDMARK_INDICES: tuple[int, int, int, int, int, int] = (
    1, 152, 263, 33, 291, 61,
)
