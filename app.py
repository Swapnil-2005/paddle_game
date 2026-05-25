```python
import streamlit as st
import cv2
import math
import numpy as np
import pandas as pd
import tempfile
import json

from ultralytics import YOLO
from collections import deque

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="AI Padel Analytics",
    layout="wide"
)

st.title("🎾 AI Powered Padel Analytics System")

st.markdown("""
Upload a padel match video to perform:

- Ball Tracking
- Player Tracking
- Shot Classification
- Analytics Dashboard
- CSV / JSON Event Export
""")

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# =====================================================
# VIDEO UPLOAD
# =====================================================

uploaded_video = st.file_uploader(
    "Upload Match Video",
    type=["mp4", "mov", "avi"]
)

# =====================================================
# PROCESS VIDEO
# =====================================================

if uploaded_video is not None:

    tfile = tempfile.NamedTemporaryFile(delete=False)

    tfile.write(uploaded_video.read())

    video_path = tfile.name

    cap = cv2.VideoCapture(video_path)

    fps = int(cap.get(cv2.CAP_PROP_FPS))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    st.success(f"Video Loaded ({total_frames} frames)")

    # =====================================================
    # OUTPUT VIDEO
    # =====================================================

    output_path = "output_padel.mp4"

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    out = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    # =====================================================
    # VARIABLES
    # =====================================================

    ball_positions = deque(maxlen=12)

    previous_ball = None

    frame_count = 0

    player_trails = {}

    player_last_positions = {}

    shot_counts = {

        "Forehand": 0,
        "Backhand": 0,
        "Smash": 0,
        "Serve": 0
    }

    current_display_shot = None

    display_counter = 0

    display_duration = 25

    cooldown_frames = 20

    last_shot_frame = -100

    event_logs = []

    # =====================================================
    # HELPER
    # =====================================================

    def get_center(box):

        x1, y1, x2, y2 = box

        return int((x1+x2)/2), int((y1+y2)/2)

    # =====================================================
    # PROCESS BUTTON
    # =====================================================

    if st.button("🚀 Run Analytics"):

        progress_bar = st.progress(0)

        frame_placeholder = st.empty()

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            annotated = frame.copy()

            current_ball = None

            detected_players = []

            # =================================================
            # YOLO DETECTION
            # =================================================

            results = model.predict(

                frame,

                conf=0.12,

                imgsz=960,

                verbose=False
            )

            boxes = results[0].boxes.xyxy.cpu().numpy()

            class_ids = results[0].boxes.cls.cpu().numpy()

            # =================================================
            # OBJECT LOOP
            # =================================================

            for box, cls_id in zip(boxes, class_ids):

                class_name = model.names[int(cls_id)]

                x1, y1, x2, y2 = map(int, box)

                cx, cy = get_center(box)

                color = (0,255,0)

                # =============================================
                # PLAYER
                # =============================================

                if class_name == "player":

                    matched_id = None

                    min_dist = 999999

                    for pid, prev_pos in player_last_positions.items():

                        dist = math.sqrt(

                            (cx - prev_pos[0])**2 +
                            (cy - prev_pos[1])**2
                        )

                        if dist < min_dist and dist < 120:

                            min_dist = dist

                            matched_id = pid

                    if matched_id is None:

                        matched_id = len(player_last_positions)

                    player_last_positions[matched_id] = (cx, cy)

                    player_colors = {

                        0: (0,255,0),
                        1: (255,0,255),
                        2: (255,255,0),
                        3: (0,165,255)
                    }

                    color = player_colors[
                        matched_id % len(player_colors)
                    ]

                    detected_players.append(
                        (cx, cy, matched_id)
                    )

                    if matched_id not in player_trails:

                        player_trails[matched_id] = deque(maxlen=20)

                    player_trails[matched_id].append((cx, cy))

                    cv2.putText(

                        annotated,

                        f"player {matched_id}",

                        (x1, y1-10),

                        cv2.FONT_HERSHEY_DUPLEX,

                        0.5,

                        color,

                        2
                    )

                # =============================================
                # RACKET
                # =============================================

                elif class_name == "racket":

                    color = (255,0,0)

                # =============================================
                # BALL
                # =============================================

                elif class_name == "ball":

                    color = (0,0,255)

                    current_ball = (cx, cy)

                    if len(ball_positions) > 0:

                        prev_x, prev_y = ball_positions[-1]

                        dist = math.sqrt(

                            (cx - prev_x)**2 +
                            (cy - prev_y)**2
                        )

                        if dist < 170:

                            ball_positions.append(current_ball)

                    else:

                        ball_positions.append(current_ball)

                # =============================================
                # DRAW BOX
                # =============================================

                cv2.rectangle(
                    annotated,
                    (x1,y1),
                    (x2,y2),
                    color,
                    2
                )

            # =================================================
            # BALL TRAIL
            # =================================================

            recent_positions = list(ball_positions)

            for i in range(1, len(recent_positions)):

                prev_pt = recent_positions[i-1]

                curr_pt = recent_positions[i]

                dist = math.sqrt(

                    (curr_pt[0] - prev_pt[0])**2 +
                    (curr_pt[1] - prev_pt[1])**2
                )

                if dist > 140:
                    continue

                cv2.line(
                    annotated,
                    prev_pt,
                    curr_pt,
                    (0,255,255),
                    1
                )

            # =================================================
            # PLAYER TRAILS
            # =================================================

            player_colors = [

                (0,255,0),
                (255,0,255),
                (255,255,0),
                (0,165,255)
            ]

            for idx, (pid, trail) in enumerate(player_trails.items()):

                pts = list(trail)

                if len(pts) < 2:
                    continue

                trail_color = player_colors[
                    idx % len(player_colors)
                ]

                for i in range(1, len(pts)):

                    prev_pt = pts[i-1]

                    curr_pt = pts[i]

                    dist = math.sqrt(

                        (curr_pt[0] - prev_pt[0])**2 +
                        (curr_pt[1] - prev_pt[1])**2
                    )

                    if dist > 80:
                        continue

                    cv2.line(
                        annotated,
                        prev_pt,
                        curr_pt,
                        trail_color,
                        1
                    )

            # =================================================
            # SHOT ANALYSIS
            # =================================================

            shot_type = None

            if previous_ball is not None and current_ball is not None:

                dx = current_ball[0] - previous_ball[0]

                dy = current_ball[1] - previous_ball[1]

                speed = math.sqrt(dx**2 + dy**2)

                if speed > 12 and abs(dx) > abs(dy):

                    if dx > 0:

                        shot_type = "Forehand"

                    else:

                        shot_type = "Backhand"

                elif dy < -25 and speed > 20:

                    shot_type = "Smash"

                elif (

                    dy < -10 and
                    speed > 10 and
                    frame_count < 80
                ):

                    shot_type = "Serve"

                # =============================================
                # EVENT STORAGE
                # =============================================

                if shot_type is not None:

                    if frame_count - last_shot_frame > cooldown_frames:

                        shot_counts[shot_type] += 1

                        last_shot_frame = frame_count

                        current_display_shot = shot_type

                        display_counter = display_duration

                        shot_player = -1

                        min_player_dist = 999999

                        for px, py, pid in detected_players:

                            player_dist = math.sqrt(

                                (current_ball[0] - px)**2 +
                                (current_ball[1] - py)**2
                            )

                            if player_dist < min_player_dist:

                                min_player_dist = player_dist

                                shot_player = pid

                        event_logs.append({

                            "frame": int(frame_count),

                            "timestamp_sec": round(
                                frame_count / fps,
                                2
                            ),

                            "shot_type": shot_type,

                            "player_id": int(shot_player),

                            "ball_x": int(current_ball[0]),

                            "ball_y": int(current_ball[1]),

                            "ball_speed": round(speed, 2)
                        })

            previous_ball = current_ball

            # =================================================
            # DASHBOARD
            # =================================================

            cv2.rectangle(
                annotated,
                (10,10),
                (300,220),
                (20,20,20),
                -1
            )

            dashboard_colors = {

                "Forehand": (0,255,0),
                "Backhand": (255,0,0),
                "Smash": (0,0,255),
                "Serve": (0,255,255)
            }

            y_pos = 55

            for shot_name, count in shot_counts.items():

                cv2.putText(
                    annotated,
                    f"{shot_name}: {count}",
                    (25,y_pos),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.9,
                    dashboard_colors[shot_name],
                    2
                )

                y_pos += 40

            # =================================================
            # POPUP
            # =================================================

            if display_counter > 0:

                popup_color = dashboard_colors.get(
                    current_display_shot,
                    (255,255,255)
                )

                popup_text = f"🎾 {current_display_shot}"

                cv2.rectangle(
                    annotated,
                    (width - 370, 20),
                    (width - 20, 85),
                    (20,20,20),
                    -1
                )

                cv2.putText(
                    annotated,
                    popup_text,
                    (width - 340, 65),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1,
                    popup_color,
                    2
                )

                display_counter -= 1

            # =================================================
            # WRITE OUTPUT
            # =================================================

            out.write(annotated)

            # =================================================
            # STREAMLIT PREVIEW
            # =================================================

            rgb_frame = cv2.cvtColor(
                annotated,
                cv2.COLOR_BGR2RGB
            )

            frame_placeholder.image(
                rgb_frame,
                channels="RGB",
                use_container_width=True
            )

            frame_count += 1

            progress_bar.progress(
                min(frame_count / total_frames, 1.0)
            )

        # =====================================================
        # RELEASE
        # =====================================================

        cap.release()

        out.release()

        # =====================================================
        # SAVE CSV + JSON
        # =====================================================

        df = pd.DataFrame(event_logs)

        df.to_csv(
            "padel_analytics.csv",
            index=False
        )

        with open(
            "padel_analytics.json",
            "w"
        ) as f:

            json.dump(event_logs, f, indent=4)

        st.success("✅ Analytics Completed!")

        # =====================================================
        # DOWNLOADS
        # =====================================================

        st.download_button(

            "⬇ Download CSV",

            open("padel_analytics.csv", "rb"),

            file_name="padel_analytics.csv"
        )

        st.download_button(

            "⬇ Download JSON",

            open("padel_analytics.json", "rb"),

            file_name="padel_analytics.json"
        )

        st.download_button(

            "⬇ Download Output Video",

            open(output_path, "rb"),

            file_name="output_padel.mp4"
        )
```
