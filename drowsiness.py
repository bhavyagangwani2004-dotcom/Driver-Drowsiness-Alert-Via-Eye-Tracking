import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import pygame  # ← for MP3 playback on Windows
import matplotlib.pyplot as plt

# ====================== CONFIGURATION ======================
CALIBRATION_DURATION_SEC = 5.0
DROWSY_THRESHOLD_SEC = 4.0
ALARM_SOUND = r'C:\Users\roshaan\Desktop\final year data\alarm.mp3'
GRAPH_SAVE_PATH = r'C:\Users\roshaan\Desktop\final year data\ear_graph.png'
# ==========================================================

# Eye landmark indices
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

def euclidean_dist(p1, p2):
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def get_ear(landmarks, eye_idxs, frame_width, frame_height):
    points = []
    for idx in eye_idxs:
        lm = landmarks[idx]
        x = int(lm.x * frame_width)
        y = int(lm.y * frame_height)
        points.append((x, y))
    A = euclidean_dist(points[1], points[5])
    B = euclidean_dist(points[2], points[4])
    C = euclidean_dist(points[0], points[3])
    ear = (A + B) / (2.0 * C) if C != 0 else 0.0
    return ear, points

def generate_ear_graph(time_history, ear_history, threshold, save_path):
    plt.figure(figsize=(12, 6))
    plt.plot(time_history, ear_history, 'b-', linewidth=2.5, label='EAR Value')
    plt.axhline(y=threshold, color='red', linestyle='--', linewidth=2,
                label=f'Drowsiness Threshold ({threshold:.3f})')
    
    plt.fill_between(time_history, ear_history, threshold,
                     where=[e < threshold for e in ear_history],
                     color='red', alpha=0.35, label='Drowsy Period')
    
    plt.xlabel('Time (seconds)')
    plt.ylabel('Eye Aspect Ratio (EAR)')
    plt.title('EAR Over Time - Before, During & After Drowsiness')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(save_path)
    plt.show()
    print(f"✅ GRAPH SAVED: {save_path}")
    print("   Perfect for your final year report & PPT!")

def main():
    print("=== DRIVER DROWSINESS DETECTION SYSTEM ===")
    print(f"Alarm after {DROWSY_THRESHOLD_SEC}s | Custom sound: alarm.mp3\n")

    # Initialize pygame mixer and load alarm sound (once)
    pygame.mixer.init()
    try:
        pygame.mixer.music.load(ALARM_SOUND)
        print("Alarm sound loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load alarm sound: {e}")
        print("Continuing without audio alert...")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot access webcam.")
        return

    # ==================== Initialize FaceLandmarker ====================
    BaseOptions = python.BaseOptions
    FaceLandmarker = vision.FaceLandmarker
    FaceLandmarkerOptions = vision.FaceLandmarkerOptions
    VisionRunningMode = vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=r'C:\Users\roshaan\Desktop\final year data\face_landmarker.task'
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False
    )
    face_landmarker = FaceLandmarker.create_from_options(options)

    # ==================== CALIBRATION PHASE ====================
    print(f"→ CALIBRATION STARTED ({CALIBRATION_DURATION_SEC} seconds)")
    print("   Look straight at camera with eyes FULLY OPEN...\n")

    calibration_start = time.time()
    ear_list = []

    while time.time() - calibration_start < CALIBRATION_DURATION_SEC:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)
        detection_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)

        if detection_result.face_landmarks:
            landmarks = detection_result.face_landmarks[0]
            h, w, _ = frame.shape
            left_ear, _ = get_ear(landmarks, LEFT_EYE_IDX, w, h)
            right_ear, _ = get_ear(landmarks, RIGHT_EYE_IDX, w, h)
            avg_ear = (left_ear + right_ear) / 2.0
            ear_list.append(avg_ear)
            cv2.putText(frame, f"Calibrating... EAR = {avg_ear:.3f}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

        cv2.imshow("Drowsiness Detection - CALIBRATION", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            return

    cv2.destroyWindow("Drowsiness Detection - CALIBRATION")

    # Set personalized EAR_THRESHOLD
    if ear_list:
        open_ear_avg = np.mean(ear_list)
        EAR_THRESHOLD = open_ear_avg * 0.65
        print(f"✅ Calibration successful! Optimal EAR = {open_ear_avg:.3f}")
        print(f"   Threshold set to {EAR_THRESHOLD:.3f}")
    else:
        EAR_THRESHOLD = 0.23
        print("⚠️ Using default threshold 0.23")

    print("\n→ MONITORING STARTED | Press 'q' to quit and see graph\n")

    # Data collection for graph
    ear_history = []
    time_history = []
    monitoring_start = time.time()

    drowsy_start_time = None
    alarm_active = False

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)
        detection_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)

        h, w, _ = frame.shape
        status = "AWAKE"
        color = (0, 255, 0)
        current_ear = 0.0

        if detection_result.face_landmarks:
            landmarks = detection_result.face_landmarks[0]
            left_ear, left_pts = get_ear(landmarks, LEFT_EYE_IDX, w, h)
            right_ear, right_pts = get_ear(landmarks, RIGHT_EYE_IDX, w, h)
            current_ear = (left_ear + right_ear) / 2.0

            for pt in left_pts + right_pts:
                cv2.circle(frame, pt, 3, (255, 255, 0), -1)

            cv2.putText(frame, f"EAR: {current_ear:.3f} (Thresh: {EAR_THRESHOLD:.3f})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            current_time = time.time() - monitoring_start
            time_history.append(current_time)
            ear_history.append(current_ear)

            if current_ear < EAR_THRESHOLD:
                if drowsy_start_time is None:
                    drowsy_start_time = time.time()
                elapsed = time.time() - drowsy_start_time
                if elapsed >= DROWSY_THRESHOLD_SEC:
                    status = "DROWSY! WAKE UP!"
                    color = (0, 0, 255)
                    alarm_active = True
                else:
                    status = f"Eyes closing... ({elapsed:.1f}s)"
                    color = (0, 165, 255)
            else:
                drowsy_start_time = None
                alarm_active = False
        else:
            status = "Face not detected"

        cv2.putText(frame, status, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
        cv2.imshow("Driver Drowsiness Detection System", frame)

        # Alarm control with pygame
        if alarm_active:
            if not pygame.mixer.music.get_busy():
                pygame.mixer.music.play(-1)  # loop forever
        else:
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    face_landmarker.close()

    # Cleanup pygame
    pygame.mixer.quit()

    # Show graph
    if len(ear_history) > 10:
        generate_ear_graph(time_history, ear_history, EAR_THRESHOLD, GRAPH_SAVE_PATH)
    else:
        print("Not enough data for graph.")

    print("System stopped. Thank you for using the project!")

if __name__ == "__main__":
    main()