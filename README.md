# 🎾 AI Powered Padel Analytics System

An AI-powered computer vision system for **Padel Match Analytics** using **YOLOv11**, **SAM2-inspired tracking**, and **rule-based shot classification**.

The system performs:

- 🟢 Player Detection & Tracking
- 🔵 Racket Detection
- 🔴 Ball Detection & Trajectory Tracking
- 🎯 Shot Classification
- 📊 Match Analytics Dashboard
- 📁 CSV & JSON Event Export

---

# 🎥 Demo

## 📥 Original Match Video

```text
assets/original.mp4
```

## 🚀 Analytics Output Video

```text
assets/output.mp4
```

---

# 📌 Features

✅ Real-time Player Detection  
✅ Ball Trajectory Visualization  
✅ Thin Virtual Tracking Trails  
✅ Shot Classification:
- Forehand
- Backhand
- Smash
- Serve

✅ Analytics Dashboard Overlay  
✅ Shot Popup Notifications  
✅ CSV Analytics Export  
✅ JSON Event Export  

---

# 🧠 Project Pipeline

## 1️⃣ Dataset Preparation

The dataset was created using:

- Roboflow
- Manual annotation
- Video frame sampling

### Classes Used

- player
- racket
- ball

### Preprocessing

- Auto-orientation
- Resize to 640x640

### Augmentations

- Horizontal Flip
- Brightness Adjustment
- Saturation
- Rotation
- Exposure Variation

---

# 2️⃣ YOLOv12 Training

A custom **YOLOv12n** model was trained on the annotated padel dataset.

The final trained model:

```text
best.pt
```

was exported and used for inference.

### Detection Responsibilities

| Object | Purpose |
|---|---|
| Player | Player localization |
| Racket | Hit zone understanding |
| Ball | Trajectory tracking |

---

# 3️⃣ Tracking System

The project uses a **SAM2-inspired temporal tracking approach** combined with:

- Motion memory
- Temporal smoothing
- Rule-based filtering

---

# 🎾 Ball Tracking Approach

Ball tracking was one of the most important components.

### Technique Used

The ball center was computed using:

```python
cx = int((x1 + x2) / 2)
cy = int((y1 + y2) / 2)
```

The center coordinates were stored over time using:

```python
deque(maxlen=N)
```

to generate smooth temporal trajectories.

### Additional Improvements

- Noise filtering
- Distance threshold filtering
- Unrealistic jump rejection
- Temporal smoothing

This helped generate stable ball trajectories even during fast rallies.

---

# 👤 Player Tracking

Players are tracked using:

- Spatial distance matching
- Temporal memory
- Persistent player IDs

Virtual trails are rendered using colored path visualization.

---

# 🎯 Shot Classification Logic

The system currently supports:

| Shot Type | Logic |
|---|---|
| Forehand | Horizontal directional rally motion |
| Backhand | Opposite horizontal directional motion |
| Smash | Fast upward aggressive trajectory |
| Serve | Initial upward launch logic |

The classification pipeline combines:

- Ball speed
- Direction vectors
- Temporal motion
- Relative player-ball position

---

# 📊 Analytics Dashboard

The system renders a live analytics overlay including:

- Shot counts
- Ball trails
- Player trails
- Shot popup notifications

---

# 📁 Output Files

The system exports:

## CSV Analytics

```text
padel_analytics.csv
```

Contains:

- frame number
- timestamp
- shot type
- player id
- ball coordinates
- ball speed

---

## JSON Event Logs

```text
padel_analytics.json
```

Contains structured event-based analytics.

---

# 🛠️ Tech Stack

| Technology | Usage |
|---|---|
| Python | Core implementation |
| YOLOv11 | Object detection |
| OpenCV | Video processing |
| NumPy | Mathematical operations |
| Pandas | CSV analytics |
| Streamlit | Deployment UI |
| Roboflow | Dataset annotation |

---

# 🚀 Streamlit Deployment

Run locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

# 📂 Project Structure

```text
PADDEL/
│
├── app.py
├── best.pt
├── requirements.txt
├── README.md
│
├── assets/
│   ├── original.mp4
│   └── output.mp4
│
├── notebooks/
│   └── paddle_final.ipynb
│
├── padel_analytics.csv
└── padel_analytics.json
```

---

# ⚠️ Current Limitations

## Serve Detection

The current rule-based serve classification still has limitations:

- Some serves are classified as forehands
- Bounce-based serve understanding is incomplete
- Lack of pose estimation for precise arm analysis

---

# 🔮 Future Improvements

Planned future enhancements:

- MediaPipe Pose Integration
- Better Serve Classification
- Bounce Detection
- Kalman Filter Based Motion Prediction
- DeepSORT / Hungarian Tracking
- Multi-camera Court Understanding
- Advanced Shot Classification

---

# 📈 Future Scope

This project can be extended for:

- Professional sports analytics
- Automated coaching systems
- Match statistics generation
- Broadcast augmentation
- AI-assisted training systems

---

# 👨‍💻 Author

Developed as part of an AI/Computer Vision internship project.