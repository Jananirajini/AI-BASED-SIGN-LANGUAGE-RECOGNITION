"""
AI-Based Sign Language Recognition (Streamlit App)
--------------------------------------------------
A self-contained, open-source Python application that classifies 12 ASL hand
signs from 21-point 3D hand landmarks (MediaPipe format). Includes:
  - Interactive hand-pose simulator & live landmark classifier
  - 2D hand skeleton visualizer & top-5 confidence chart
  - Multi-model trainer (Random Forest, MLP Neural Network, SVM) with metrics
  - Sign-to-Sentence builder and Dataset Explorer
Runs 100% locally with no paid APIs or external hardware required.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from generate_data import (
    HAND_CONNECTIONS,
    SIGN_PROFILES,
    _generate_hand_pose,
    generate_dataset,
    get_feature_columns,
)

# ------------------------------------------------------------------
# Page Configuration
# ------------------------------------------------------------------
st.set_page_config(
    page_title="AI Sign Language Recognition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = os.path.join("data", "sign_landmarks.csv")
FEATURE_COLS = get_feature_columns()


# ------------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return generate_dataset(save_path=path)
    return pd.read_csv(path)


def build_model(model_name: str, random_state: int = 42):
    """Create a scikit-learn classification pipeline."""
    if model_name == "Random Forest":
        return Pipeline([
            ("clf", RandomForestClassifier(n_estimators=150, random_state=random_state))
        ])
    elif model_name == "Neural Network (MLP)":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, random_state=random_state)),
        ])
    else:  # SVM (RBF)
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=random_state)),
        ])


def plot_hand_skeleton(points_21x3: np.ndarray, title: str = "Hand Landmark Skeleton"):
    """Render a clean 2D skeleton plot from 21 (x, y, z) landmarks."""
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    # Draw bones
    for i, j in HAND_CONNECTIONS:
        ax.plot(
            [points_21x3[i, 0], points_21x3[j, 0]],
            [points_21x3[i, 1], points_21x3[j, 1]],
            color="#38bdf8",
            linewidth=2.5,
            alpha=0.85,
        )

    # Highlight fingertips vs joints
    fingertips = [4, 8, 12, 16, 20]
    joints = [i for i in range(21) if i not in fingertips]
    ax.scatter(points_21x3[joints, 0], points_21x3[joints, 1], c="#e2e8f0", s=38, zorder=4)
    ax.scatter(points_21x3[fingertips, 0], points_21x3[fingertips, 1], c="#f43f5e", s=70, zorder=5)
    ax.scatter(points_21x3[0, 0], points_21x3[0, 1], c="#22c55e", s=95, zorder=6, label="Wrist")

    ax.set_title(title, color="#f8fafc", fontsize=12, pad=10)
    ax.set_xlim(-0.58, 0.45)
    ax.set_ylim(-0.15, 0.85)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray, labels: list):
    """Render a compact confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    short_labels = [lbl.split(" ")[0] for lbl in labels]
    ax.set_xticks(range(len(short_labels)))
    ax.set_yticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=45, ha="right")
    ax.set_yticklabels(short_labels)
    ax.set_xlabel("Predicted Sign")
    ax.set_ylabel("True Sign")
    ax.set_title("Test Set Confusion Matrix")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )
    plt.tight_layout()
    return fig


# ------------------------------------------------------------------
# Session State Initialization
# ------------------------------------------------------------------
if "sentence_tokens" not in st.session_state:
    st.session_state.sentence_tokens = []

# ------------------------------------------------------------------
# Sidebar Controls
# ------------------------------------------------------------------
st.sidebar.title("🤟 Control Panel")
model_choice = st.sidebar.selectbox(
    "Classifier Architecture",
    ["Random Forest", "Neural Network (MLP)", "SVM (RBF)"],
)
test_size = st.sidebar.slider("Test Split Ratio", 0.15, 0.40, 0.20, 0.05)

df = load_data(DATA_PATH)
X = df[FEATURE_COLS].values
y = df["label"].values
labels = sorted(df["label"].unique())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y
)

model = build_model(model_choice)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)

st.sidebar.metric("Active Model Accuracy", f"{test_acc * 100:.1f}%")
st.sidebar.caption(f"Dataset: {len(df)} samples · {len(labels)} signs · 63 features (21×3)")

# ------------------------------------------------------------------
# Header & Tabs
# ------------------------------------------------------------------
st.title("AI-Based Sign Language Recognition")
st.write(
    "Classify **12 American Sign Language (ASL) hand gestures** using 21-point 3D hand landmark "
    "geometry and open-source machine learning models — no webcam or paid API required."
)

tab_predict, tab_train, tab_sentence, tab_data = st.tabs([
    "🖐 Live Classifier",
    "📊 Model Evaluation",
    "💬 Sentence Builder",
    "📁 Dataset Explorer",
])

# ------------------------------------------------------------------
# Tab 1: Interactive Classifier
# ------------------------------------------------------------------
with tab_predict:
    col_ctrl, col_viz, col_out = st.columns([1.1, 1.0, 1.1])

    with col_ctrl:
        st.subheader("Input Hand Pose")
        mode = st.radio(
            "Input Mode",
            ["Select Preset Sign", "Custom Finger Sliders", "Upload Landmark CSV"],
            horizontal=False,
        )

        if mode == "Select Preset Sign":
            chosen_sign = st.selectbox("Choose ASL Sign to Simulate", labels)
            t_c, i_c, m_c, r_c, p_c, t_sp, f_sp = SIGN_PROFILES[chosen_sign]
            noise = st.slider("Tracking Noise (Jitter)", 0.0, 0.06, 0.012, 0.004)
            pts = _generate_hand_pose(t_c, i_c, m_c, r_c, p_c, t_sp, f_sp, noise_std=noise)
        elif mode == "Custom Finger Sliders":
            st.caption("0.0 = Extended straight · 1.0 = Curled into palm")
            t_c = st.slider("Thumb Curl", 0.0, 1.0, 0.80, 0.05)
            i_c = st.slider("Index Curl", 0.0, 1.0, 0.02, 0.05)
            m_c = st.slider("Middle Curl", 0.0, 1.0, 0.02, 0.05)
            r_c = st.slider("Ring Curl", 0.0, 1.0, 0.95, 0.05)
            p_c = st.slider("Pinky Curl", 0.0, 1.0, 0.95, 0.05)
            f_sp = st.slider("Finger Spread", 0.0, 0.14, 0.10, 0.01)
            pts = _generate_hand_pose(t_c, i_c, m_c, r_c, p_c, 0.0, f_sp, noise_std=0.005)
        else:
            uploaded = st.file_uploader("Upload CSV with 63 landmark columns", type=["csv"])
            if uploaded is not None:
                udf = pd.read_csv(uploaded)
                pts = udf[FEATURE_COLS].iloc[0].values.reshape(21, 3)
            else:
                st.info("Upload a CSV matching `data/sign_landmarks.csv` format, or using default sign **V**.")
                pts = _generate_hand_pose(*SIGN_PROFILES["V (Peace/Two)"], noise_std=0.01)

    with col_viz:
        st.subheader("2D Skeleton View")
        st.pyplot(plot_hand_skeleton(pts, title="Normalized 21-Point Hand"))

    with col_out:
        st.subheader("Prediction Result")
        probs = model.predict_proba(pts.flatten().reshape(1, -1))[0]
        top_idx = np.argsort(probs)[::-1]
        pred_label = model.classes_[top_idx[0]]
        pred_conf = probs[top_idx[0]] * 100

        st.success(f"**Predicted Sign:** {pred_label}")
        st.metric("Confidence", f"{pred_conf:.1f}%")

        # Top-5 probability table/bar chart
        top_df = pd.DataFrame({
            "Sign": [model.classes_[i] for i in top_idx[:5]],
            "Probability (%)": [round(probs[i] * 100, 1) for i in top_idx[:5]],
        }).set_index("Sign")
        st.bar_chart(top_df)

        if st.button("➕ Add Predicted Sign to Sentence", use_container_width=True):
            st.session_state.sentence_tokens.append(pred_label.split(" ")[0])
            st.toast(f"Added '{pred_label.split(' ')[0]}' to sentence!")

# ------------------------------------------------------------------
# Tab 2: Model Evaluation
# ------------------------------------------------------------------
with tab_train:
    st.subheader(f"Evaluation — {model_choice}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Test Accuracy", f"{test_acc * 100:.2f}%")
    m2.metric("Training Samples", len(X_train))
    m3.metric("Test Samples", len(X_test))

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        st.pyplot(plot_confusion_matrix(cm, labels))
    with c2:
        st.markdown("**Classification Report**")
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose().round(3)
        st.dataframe(report_df, height=400, use_container_width=True)

# ------------------------------------------------------------------
# Tab 3: Sentence Builder
# ------------------------------------------------------------------
with tab_sentence:
    st.subheader("Sign-to-Text Sentence Builder")
    st.write("Click signs below (or send predictions from the Live Classifier tab) to compose text.")

    cols = st.columns(6)
    for idx, sign in enumerate(labels):
        letter = sign.split(" ")[0]
        if cols[idx % 6].button(sign, key=f"btn_{letter}", use_container_width=True):
            st.session_state.sentence_tokens.append(letter)

    b1, b2, b3 = st.columns(3)
    if b1.button("␣ Add Space", use_container_width=True):
        st.session_state.sentence_tokens.append(" ")
    if b2.button("⌫ Backspace", use_container_width=True) and st.session_state.sentence_tokens:
        st.session_state.sentence_tokens.pop()
    if b3.button("🗑 Clear All", use_container_width=True):
        st.session_state.sentence_tokens = []

    composed = "".join(st.session_state.sentence_tokens)
    st.text_area("Composed Output", value=composed, height=100, disabled=True)

# ------------------------------------------------------------------
# Tab 4: Dataset Explorer
# ------------------------------------------------------------------
with tab_data:
    st.subheader("Landmark Dataset Explorer")
    st.write(f"Loaded `{DATA_PATH}` with **{len(df)} rows** and **{df.shape[1]} columns**.")

    counts = df["label"].value_counts().sort_index()
    st.bar_chart(counts)

    with st.expander("Preview Raw Dataset (first 20 rows)"):
        st.dataframe(df.head(20), use_container_width=True)

    st.markdown("---")
    st.markdown("**Regenerate Synthetic Dataset**")
    r1, r2 = st.columns(2)
    n_samples = r1.number_input("Samples per sign", min_value=20, max_value=300, value=80, step=10)
    n_noise = r2.slider("Dataset noise std", 0.005, 0.05, 0.015, 0.005)
    if st.button("🔄 Regenerate Dataset"):
        generate_dataset(samples_per_sign=int(n_samples), noise_std=float(n_noise), save_path=DATA_PATH)
        st.cache_data.clear()
        st.success("Dataset regenerated! Refresh or interact to retrain.")
        st.rerun()
