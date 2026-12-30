"""
Synthetic 21-Point Hand Landmark Dataset Generator for Sign Language Recognition.
Generates wrist-normalized 3D coordinates (x, y, z) matching the standard
MediaPipe Hands 21-landmark topology for 12 common ASL signs.
"""

import os
import numpy as np
import pandas as pd

# Standard MediaPipe 21 hand landmark names
LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_FINGER_MCP", "INDEX_FINGER_PIP", "INDEX_FINGER_DIP", "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP", "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP", "RING_FINGER_PIP", "RING_FINGER_DIP", "RING_FINGER_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
]

# Finger curl definitions: 0.0 = fully extended, 1.0 = tightly curled into palm
# Order: (thumb, index, middle, ring, pinky, thumb_spread_x, finger_spread)
SIGN_PROFILES = {
    "A (Fist)":        (0.25, 0.95, 0.95, 0.95, 0.95,  0.10, 0.02),
    "B (Flat Hand)":   (0.85, 0.02, 0.02, 0.02, 0.02, -0.05, 0.03),
    "C (Curve)":       (0.40, 0.45, 0.45, 0.45, 0.45,  0.12, 0.03),
    "D (Point Up)":    (0.65, 0.02, 0.90, 0.90, 0.90,  0.02, 0.04),
    "F (OK Sign)":     (0.50, 0.55, 0.05, 0.05, 0.05,  0.06, 0.06),
    "I (Pinky Up)":    (0.80, 0.95, 0.95, 0.95, 0.02, -0.02, 0.04),
    "L (L-Shape)":     (0.02, 0.02, 0.95, 0.95, 0.95,  0.22, 0.04),
    "O (Circle)":      (0.55, 0.65, 0.65, 0.65, 0.65,  0.08, 0.01),
    "U (Two Together)":(0.80, 0.02, 0.02, 0.95, 0.95, -0.02, 0.01),
    "V (Peace/Two)":   (0.80, 0.02, 0.02, 0.95, 0.95, -0.02, 0.10),
    "W (Three)":       (0.80, 0.02, 0.02, 0.02, 0.95, -0.02, 0.08),
    "Y (Hang Loose)":  (0.02, 0.95, 0.95, 0.95, 0.02,  0.22, 0.05),
}

# Hand skeleton bone connections for visualization
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (0, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # Pinky
    (5, 9), (9, 13), (13, 17),               # Palm knuckles
]


def _generate_hand_pose(thumb_curl, idx_curl, mid_curl, ring_curl, pinky_curl,
                        thumb_spread=0.10, finger_spread=0.04,
                        noise_std=0.012, rng=None):
    """Synthesize a single 21x3 normalized hand landmark array."""
    if rng is None:
        rng = np.random.default_rng()

    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.0, 0.0, 0.0]  # WRIST origin

    # Thumb (landmarks 1..4)
    pts[1] = [-0.14, 0.10, 0.01]
    pts[2] = [-0.24 - thumb_spread * 0.4, 0.22, 0.02]
    t_angle = thumb_curl * 1.15
    pts[3] = pts[2] + [-0.12 * np.cos(t_angle) - thumb_spread * 0.3,
                       0.12 * np.sin(np.pi / 2 - t_angle * 0.6),
                       0.04 * thumb_curl]
    pts[4] = pts[3] + [-0.10 * np.cos(t_angle * 1.2) + 0.08 * thumb_curl,
                       0.10 * np.cos(t_angle),
                       0.06 * thumb_curl]

    # Four fingers: index, middle, ring, pinky
    finger_specs = [
        (5,  -0.15, 0.38, 0.13, 0.09, 0.07, idx_curl,   -1.5 * finger_spread),
        (9,  -0.04, 0.41, 0.15, 0.10, 0.08, mid_curl,   -0.4 * finger_spread),
        (13,  0.06, 0.38, 0.14, 0.09, 0.07, ring_curl,   0.6 * finger_spread),
        (17,  0.16, 0.33, 0.11, 0.07, 0.06, pinky_curl,  1.5 * finger_spread),
    ]

    for mcp_idx, mx, my, l1, l2, l3, curl, spread in finger_specs:
        pts[mcp_idx] = [mx, my, 0.0]
        # PIP
        a1 = curl * 1.1
        pts[mcp_idx + 1] = pts[mcp_idx] + [
            spread * 0.5,
            l1 * np.cos(a1),
            -l1 * np.sin(a1) * 0.6,
        ]
        # DIP
        a2 = curl * 1.85
        pts[mcp_idx + 2] = pts[mcp_idx + 1] + [
            spread * 0.35,
            l2 * np.cos(a2),
            -l2 * np.sin(a2) * 0.7,
        ]
        # TIP
        a3 = curl * 2.4
        pts[mcp_idx + 3] = pts[mcp_idx + 2] + [
            spread * 0.25,
            l3 * np.cos(a3),
            -l3 * np.sin(a3) * 0.7,
        ]

    # Random slight 2D rotation (hand tilt) & isotropic scale jitter
    angle = rng.normal(0.0, 0.07)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    scale = rng.uniform(0.92, 1.08)
    pts = (pts @ rot.T) * scale

    # Add landmark tracking noise
    if noise_std > 0:
        pts += rng.normal(0.0, noise_std, size=pts.shape).astype(np.float32)
        pts[0] = [0.0, 0.0, 0.0]

    return pts


def get_feature_columns():
    cols = []
    for name in LANDMARK_NAMES:
        cols.extend([f"{name}_x", f"{name}_y", f"{name}_z"])
    return cols


def generate_dataset(samples_per_sign=80, noise_std=0.015, seed=42, save_path="data/sign_landmarks.csv"):
    """Create and save the synthetic sign language landmark dataset."""
    rng = np.random.default_rng(seed)
    rows = []
    for label, params in SIGN_PROFILES.items():
        t_c, i_c, m_c, r_c, p_c, t_sp, f_sp = params
        for _ in range(samples_per_sign):
            # Small intra-class variation in finger curls
            pts = _generate_hand_pose(
                np.clip(t_c + rng.normal(0, 0.05), 0.0, 1.0),
                np.clip(i_c + rng.normal(0, 0.05), 0.0, 1.0),
                np.clip(m_c + rng.normal(0, 0.05), 0.0, 1.0),
                np.clip(r_c + rng.normal(0, 0.05), 0.0, 1.0),
                np.clip(p_c + rng.normal(0, 0.05), 0.0, 1.0),
                thumb_spread=t_sp + rng.normal(0, 0.015),
                finger_spread=max(0.0, f_sp + rng.normal(0, 0.01)),
                noise_std=noise_std,
                rng=rng,
            )
            row = pts.flatten().tolist()
            row.append(label)
            rows.append(row)

    df = pd.DataFrame(rows, columns=get_feature_columns() + ["label"])
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    df.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(f"Generated {len(df)} samples across {df['label'].nunique()} signs -> data/sign_landmarks.csv")
