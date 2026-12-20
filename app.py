import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import base64
import imageio
import math

st.set_page_config(page_title="DRS System - Visual Edge", layout="wide")

def add_bg_image():
    if os.path.exists("cri.jfif"):
        with open("cri.jfif", "rb") as f:
            data = base64.b64encode(f.read()).decode()
        st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpeg;base64,{data}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        h1 {{ color: yellow !important; text-shadow: 2px 2px 4px black; }}
        </style>
        """, unsafe_allow_html=True)

def draw_3d_stumps(frame, stump_x, stump_y1, stump_y2):
    shadow_offset = 8
    for sx in [stump_x-18, stump_x, stump_x+18]:
        cv2.line(frame,
                (sx+shadow_offset, stump_y1+shadow_offset),
                (sx+shadow_offset, stump_y2+shadow_offset),
                (50,50,50), 6)
    for sx in [stump_x-18, stump_x, stump_x+18]:
        cv2.line(frame, (sx, stump_y1), (sx, stump_y2), (255,255,255), 5)
        cv2.line(frame, (sx-2, stump_y1), (sx-2, stump_y2), (200,200,255), 2)
    cv2.line(frame, (stump_x-22, stump_y1),
             (stump_x+22, stump_y1), (255,220,100), 4)
    cv2.ellipse(frame, (stump_x, stump_y2+5), (30,8), 0, 0, 180, (100,80,50), -1)
    return frame

def ai_detect_ball(frame, ball_color="Red Ball", last_pos=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    if ball_color == "Red Ball":
        m1 = cv2.inRange(hsv, np.array([0, 120, 70]), np.array([10, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([170, 120, 70]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
    else:
        mask = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 35, 255]))

    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_ball = None
    best_score = 0

    for c in contours:
        area = cv2.contourArea(c)
        if 30 < area < 600:
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0:
                continue
            circularity = 4 * math.pi * (area / (perimeter * perimeter))
            if circularity < 0.6:
                continue
            (x, y), radius = cv2.minEnclosingCircle(c)
            cx, cy = int(x), int(y)

            if last_pos is not None:
                dist = math.hypot(cx - last_pos[0], cy - last_pos[1])
                if dist > 65:
                    continue

            if circularity > best_score:
                best_score = circularity
                best_ball = (cx, cy)

    return best_ball

def detect_visual_edge(trail, angle_threshold=22):
    """
    শব্দ ছাড়াই বলের গতিপথের হঠাৎ দিক পরিবর্তন (deflection) দেখে 
    ব্যাটে লেগেছে কি না তা নির্ণয় করে।
    """
    if len(trail) < 5:
        return False, 0.0
    p1, p2, p3 = trail[-5], trail[-3], trail[-1]
    v1 = (p2[0] - p1[0], p2[1] - p1[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])

    mag1 = math.hypot(*v1)
    mag2 = math.hypot(*v2)
    if mag1 < 3 or mag2 < 3:
        return False, 0.0

    dot = v1[0]*v2[0] + v1[1]*v2[1]
    cos_angle = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    angle = math.degrees(math.acos(cos_angle))

    return angle >= angle_threshold, round(angle, 1)

add_bg_image()

st.markdown("""
<style>
.stButton button {
    background: linear-gradient(45deg, #1a6b1a, #2da82d);
    color: white; border: none;
    border-radius: 10px; font-weight: bold;
}
section[data-testid="stSidebar"] {
    background: rgba(0,0,0,0.7) !important;
}
section[data-testid="stSidebar"] * {
    color: white !important;
}
.stMetric {
    background: rgba(0,0,0,0.6);
    border-radius: 10px; padding: 10px;
    border: 1px solid rgba(255,255,255,0.2);
}
</style>
""", unsafe_allow_html=True)

st.title("🏏 HAWKEYE DRS SYSTEM (Clean Visual Edge)")

st.sidebar.header("Settings")
ball_color = st.sidebar.radio("Ball Color:", ["Red Ball", "White Ball"])
stump_x = st.sidebar.slider("Stumps X", 100, 700, 350)
stump_y1 = st.sidebar.slider("Stumps Top", 50, 300, 150)
stump_y2 = st.sidebar.slider("Stumps Bottom", 200, 500, 380)
edge_sensitivity = st.sidebar.slider("Edge Deflection Angle (°)", 10, 60, 22)

uploaded = st.file_uploader("Cricket video upload করুন", type=["mp4","avi","mov"])

if uploaded is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded.read())
    tfile.close()

    st.success("🤖 AI Analyzing Video (No Audio Needed)...")
    cap = cv2.VideoCapture(tfile.name)
    trail = []
    predicted = []
    key_frames = []
    out_count = 0
    not_out_count = 0
    edge_detected = False
    max_deflection = 0.0
    last_pos = None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    progress = st.progress(0)
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        count += 1
        if total > 0:
            progress.progress(min(count/total, 1.0))
        frame = cv2.resize(frame, (720, 480))
        frame = draw_3d_stumps(frame, stump_x, stump_y1, stump_y2)

        ball = ai_detect_ball(frame, ball_color=ball_color, last_pos=last_pos)
        ball_found = False

        if ball:
            cx, cy = ball
            last_pos = (cx, cy)
            ball_found = True
            trail.append((cx, cy))
            if len(trail) > 40:
                trail.pop(0)

            # শব্দ ছাড়াই ব্যাটে লেগেছে কি না (Visual Deflection) চেক করা
            is_edge, angle = detect_visual_edge(trail, angle_threshold=edge_sensitivity)
            if angle > max_deflection:
                max_deflection = angle
            if is_edge:
                edge_detected = True

            # কোনো লাল বা হলুদ দাগ ছাড়াই শুধু পরিষ্কার প্রেডিকশন ক্যালকুলেশন
            if len(trail) >= 5:
                last = trail[-1]
                prev = trail[-3]
                dx = last[0] - prev[0]
                dy = last[1] - prev[1]
                predicted = []
                for s in range(1, 14):
                    px = int(last[0] + dx * s)
                    py = int(last[1] + dy * s)
                    if 0 <= px < 720 and 0 <= py < 480:
                        predicted.append((px, py))

        hitting = any(
            stump_x-32 <= pt[0] <= stump_x+32 and
            stump_y1 <= pt[1] <= stump_y2
            for pt in predicted
        )

        if ball_found:
            if hitting:
                out_count += 1
            else:
                not_out_count += 1

        if count % 6 == 0:
            key_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()
    os.unlink(tfile.name)

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Frames", total)
    c2.metric("Visual Edge", "YES (Bat Hit)" if edge_detected else "NO")
    c3.metric("Max Deflection", f"{max_deflection}°")
    c4.metric("Stump Hits (Frames)", out_count)

    # সিদ্ধান্ত: ব্যাটে লাগলে LBW হয় না (Not Out), না লাগলে স্টাম্প হিট করলে OUT
    if edge_detected:
        st.warning("# 🏏 EDGE DETECTED! (ব্যাটে লেগেছে - Visual Deflection)")
    elif out_count > 0:
        st.error("# 🔴 OUT! LBW!")
    else:
        st.success("# ✅ NOT OUT!")

    if key_frames:
        st.subheader("🎬 Clean Video Preview (লাল-হলুদ দাগ ছাড়া)")
        cols = st.columns(3)
        for i, col in enumerate(cols):
            if i < len(key_frames):
                idx = i * max(1, (len(key_frames) // 3))
                if idx < len(key_frames):
                    col.image(key_frames[idx], width=400)
