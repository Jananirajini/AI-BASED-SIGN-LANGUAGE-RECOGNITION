# AI-Based Sign Language Recognition

An interactive, open-source Python web application that recognizes **12 American Sign Language (ASL) hand signs** from normalized 21-point 3D hand landmarks (standard MediaPipe Hands topology). Built with Streamlit and scikit-learn, the app runs 100% locally with no paid APIs or external hardware required.

## Features
- **Live Landmark Classifier**: Simulate any of the 12 ASL signs, adjust finger curl/spread sliders manually, or upload a landmark CSV to get instant predictions and top-5 confidence charts.
- **2D Hand Skeleton Visualization**: Real-time visualization of the 21 hand landmarks, bones, fingertips, and wrist origin.
- **Multi-Model Training & Evaluation**: Switch between **Random Forest**, **MLP Neural Network**, and **SVM (RBF)** classifiers and inspect accuracy, confusion matrices, and per-class classification reports.
- **Sign-to-Text Sentence Builder**: Compose words and phrases from predicted or clicked signs.
- **Built-in Dataset Explorer**: Inspect class distributions and regenerate synthetic training data with custom sample counts and tracking noise.

## Tech Stack
- **Language**: Python 3.9+
- **UI Framework**: Streamlit
- **Machine Learning**: scikit-learn (RandomForest, MLPClassifier, SVC)
- **Data & Visualization**: pandas, NumPy, Matplotlib

## Project Structure
```text
ai_sign_language_recognition/
├── app.py                   # Main Streamlit web application
├── generate_data.py         # Synthetic 21-point hand landmark dataset generator
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
└── data/
    └── sign_landmarks.csv   # Pre-generated ready-to-run dataset (960 samples)
```

## Setup & Run Locally
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **(Optional) Regenerate the dataset:**
   ```bash
   python generate_data.py
   ```
3. **Launch the app:**
   ```bash
   streamlit run app.py
   ```
