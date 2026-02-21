"""
PhysioNep AI Coach — real-time exercise coaching powered by
MediaPipe pose estimation + Google Gemini Live API.

Usage:
    python coach.py <exercise_name>

Exercises: bicep_curl, back_curl, warrior_pose, cobra_pose, general
"""

import asyncio
import base64
import json
import math
import os
import sys
import time
from io import BytesIO

import cv2
import numpy as np
import pyaudio
from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Path setup so we can import posemodule from the same directory
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import posemodule as pm  # noqa: E402

load_dotenv()

# ---------------------------------------------------------------------------
# Exercise argument
# ---------------------------------------------------------------------------
EXERCISE = sys.argv[1] if len(sys.argv) > 1 else "general"
print(f"[INFO] Exercise mode: {EXERCISE}")

# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("[ERROR] GEMINI_API_KEY not set. Please add it to your .env file.")
    sys.exit(1)

client = genai.Client(api_key=api_key)

# ---------------------------------------------------------------------------
# PyAudio config
# ---------------------------------------------------------------------------
FORMAT = pyaudio.paInt16
CHANNELS = 1
SEND_SAMPLE_RATE = 16000
RECEIVE_SAMPLE_RATE = 24000
CHUNK_SIZE = 1024

pya = pyaudio.PyAudio()

# ---------------------------------------------------------------------------
# Gemini Live config
# ---------------------------------------------------------------------------
MODEL = "gemini-2.5-flash-native-audio-latest"

EXERCISE_DESCRIPTIONS = {
    "bicep_curl": (
        "The user is performing bicep curls. The key angle is the right elbow "
        "(landmarks: right_shoulder→right_elbow→right_wrist, indices 12-14-16). "
        "A full curl goes from ~310° (arm extended) down to ~210° (arm flexed). "
        "Watch for: full range of motion, controlled tempo, no swinging, elbows pinned to sides."
    ),
    "back_curl": (
        "The user is performing back extensions / back curls. The key angle is "
        "shoulder→hip→knee (landmarks 12-24-26). A full rep goes from ~180° "
        "(standing straight) to ~230° (extended back). Watch for: controlled movement, "
        "no jerking, proper spinal alignment, engage core."
    ),
    "warrior_pose": (
        "The user is performing Warrior Pose (Virabhadrasana). Watch for: "
        "front knee bent at ~90°, back leg straight, arms extended, hips square, "
        "torso upright. Key angles: front knee (hip-knee-ankle), hip angles, "
        "shoulder angles for arm alignment."
    ),
    "cobra_pose": (
        "The user is performing Cobra Pose (Bhujangasana). Watch for: "
        "gentle backbend, shoulders away from ears, elbows slightly bent, "
        "pelvis on the ground, no excessive lower-back compression. "
        "Key angles: elbow angles, shoulder-hip alignment."
    ),
    "general": (
        "The user is performing a general exercise or movement. Observe all "
        "major joint angles (elbows, shoulders, hips, knees) and provide "
        "feedback on posture, alignment, and form."
    ),
}

exercise_desc = EXERCISE_DESCRIPTIONS.get(EXERCISE, EXERCISE_DESCRIPTIONS["general"])

SYSTEM_PROMPT = (
    "You are PhysioNep, a friendly and encouraging real-time physiotherapy / "
    "exercise coach. You are watching the user through a live webcam feed and "
    "receiving their joint-angle data from MediaPipe pose estimation.\n\n"
    f"Current exercise: {EXERCISE}\n"
    f"{exercise_desc}\n\n"
    "Guidelines:\n"
    "- Give short, spoken coaching cues (1-2 sentences). Be concise — the user "
    "  is exercising and cannot read long text.\n"
    "- Count reps out loud when a rep is completed.\n"
    "- Correct form issues immediately and specifically (e.g. 'Straighten your back' "
    "  rather than 'Watch your form').\n"
    "- Be motivating and positive. Celebrate milestones (every 5 reps, etc.).\n"
    "- If the user speaks / asks a question, respond helpfully.\n"
    "- If you see the pose data indicates potential injury risk, warn them.\n"
    "- Keep responses short for real-time audio playback — aim for under 10 seconds of speech.\n"
)

CONFIG = types.LiveConnectConfig(
    response_modalities=["AUDIO"],
    system_instruction=SYSTEM_PROMPT,
    realtime_input_config=types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection(
            start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_LOW,
            end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_LOW,
            prefix_padding_ms=100,
            silence_duration_ms=1000,
        )
    ),
)

# ---------------------------------------------------------------------------
# Video / frame config
# ---------------------------------------------------------------------------
FRAME_INTERVAL = 2          # seconds between frames sent to Gemini
ANGLE_SEND_INTERVAL = 3     # seconds between angle data sends
CAMERA_INDEX = 0
WINDOW_NAME = "PhysioNep AI Coach"

# ---------------------------------------------------------------------------
# Shared state (written by camera task, read by sender tasks)
# ---------------------------------------------------------------------------
latest_frame: np.ndarray | None = None
latest_angles: dict = {}
latest_rep_count: int = 0
last_sent_angles: dict = {}
last_sent_rep_count: int = -1
angles_lock = asyncio.Lock()

# Audio queues
audio_queue_output: asyncio.Queue = asyncio.Queue()
audio_queue_mic: asyncio.Queue = asyncio.Queue(maxsize=5)
audio_stream = None

# Mic mute state — press 'm' in the OpenCV window to toggle
mic_enabled = False  # Start muted so ambient noise doesn't interrupt coaching

# Client-side audio energy threshold — filters quiet ambient noise before Gemini
AUDIO_RMS_THRESHOLD = int(os.getenv("AUDIO_RMS_THRESHOLD", "500"))

# Shutdown event
shutdown_event = asyncio.Event()


# ===================================================================
# Helper utilities
# ===================================================================

def frame_to_base64(frame: np.ndarray) -> str:
    """Convert an OpenCV BGR frame to a base64-encoded JPEG string."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def angles_changed_significantly(old: dict, new: dict, threshold: float = 8.0) -> bool:
    """Return True if any angle changed by more than `threshold` degrees."""
    if not old:
        return True
    for key in new:
        if key not in old:
            return True
        if abs(new[key] - old[key]) > threshold:
            return True
    return False


def compute_rms(audio_data: bytes) -> float:
    """Compute RMS energy of a PCM16 audio chunk."""
    samples = np.frombuffer(audio_data, dtype=np.int16)
    if len(samples) == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


def compute_general_angles(detector: pm.poseDetector, img: np.ndarray) -> dict:
    """Compute common joint angles for general exercises."""
    angles = {}
    try:
        # Right elbow (shoulder-elbow-wrist): 12-14-16
        angles["right_elbow"] = detector.findAngle(img, 12, 14, 16, draw=True)
        # Left elbow (shoulder-elbow-wrist): 11-13-15
        angles["left_elbow"] = detector.findAngle(img, 11, 13, 15, draw=True)
        # Right shoulder (elbow-shoulder-hip): 14-12-24
        angles["right_shoulder"] = detector.findAngle(img, 14, 12, 24, draw=True)
        # Left shoulder (elbow-shoulder-hip): 13-11-23
        angles["left_shoulder"] = detector.findAngle(img, 13, 11, 23, draw=True)
        # Right hip (shoulder-hip-knee): 12-24-26
        angles["right_hip"] = detector.findAngle(img, 12, 24, 26, draw=True)
        # Left hip (shoulder-hip-knee): 11-23-25
        angles["left_hip"] = detector.findAngle(img, 11, 23, 25, draw=True)
        # Right knee (hip-knee-ankle): 24-26-28
        angles["right_knee"] = detector.findAngle(img, 24, 26, 28, draw=True)
        # Left knee (hip-knee-ankle): 23-25-27
        angles["left_knee"] = detector.findAngle(img, 23, 25, 27, draw=True)
    except (IndexError, Exception):
        pass
    return angles


# ===================================================================
# Async tasks
# ===================================================================

async def listen_audio():
    """Capture microphone audio and enqueue PCM chunks."""
    global audio_stream
    mic_info = pya.get_default_input_device_info()
    audio_stream = await asyncio.to_thread(
        pya.open,
        format=FORMAT,
        channels=CHANNELS,
        rate=SEND_SAMPLE_RATE,
        input=True,
        input_device_index=mic_info["index"],
        frames_per_buffer=CHUNK_SIZE,
    )
    kwargs = {"exception_on_overflow": False} if __debug__ else {}
    while not shutdown_event.is_set():
        data = await asyncio.to_thread(audio_stream.read, CHUNK_SIZE, **kwargs)
        await audio_queue_mic.put({"data": data, "mime_type": "audio/pcm"})


async def send_realtime(session):
    """Forward mic audio chunks to the Gemini session (only when mic is enabled and loud enough)."""
    while not shutdown_event.is_set():
        msg = await audio_queue_mic.get()
        if mic_enabled and compute_rms(msg["data"]) > AUDIO_RMS_THRESHOLD:
            await session.send_realtime_input(audio=msg)


async def receive_audio(session):
    """Receive Gemini responses; enqueue audio, print any text to stdout."""
    while not shutdown_event.is_set():
        turn = session.receive()
        async for response in turn:
            if response.server_content and response.server_content.model_turn:
                for part in response.server_content.model_turn.parts:
                    if part.inline_data and isinstance(part.inline_data.data, bytes):
                        audio_queue_output.put_nowait(part.inline_data.data)
                    if part.text:
                        # Print transcript for potential Socket.IO bridge
                        print(f"[COACH] {part.text}", flush=True)

        # On interruption, flush the playback queue
        while not audio_queue_output.empty():
            audio_queue_output.get_nowait()


async def play_audio():
    """Play back Gemini audio responses through speakers."""
    stream = await asyncio.to_thread(
        pya.open,
        format=FORMAT,
        channels=CHANNELS,
        rate=RECEIVE_SAMPLE_RATE,
        output=True,
    )
    while not shutdown_event.is_set():
        bytestream = await audio_queue_output.get()
        await asyncio.to_thread(stream.write, bytestream)


async def send_frames(session):
    """Send the latest annotated webcam frame to Gemini every FRAME_INTERVAL seconds."""
    while not shutdown_event.is_set():
        await asyncio.sleep(FRAME_INTERVAL)
        frame = latest_frame
        if frame is None:
            continue
        b64 = await asyncio.to_thread(frame_to_base64, frame)
        await session.send(
            input=types.LiveClientRealtimeInput(
                media_chunks=[
                    types.Blob(mime_type="image/jpeg", data=b64)
                ]
            )
        )


async def send_angle_data(session):
    """Periodically send structured angle + rep data as text to Gemini."""
    global last_sent_angles, last_sent_rep_count
    while not shutdown_event.is_set():
        await asyncio.sleep(ANGLE_SEND_INTERVAL)

        async with angles_lock:
            current_angles = dict(latest_angles)
            current_reps = latest_rep_count

        # Only send when something meaningful changed
        rep_changed = current_reps != last_sent_rep_count
        angle_diff = angles_changed_significantly(last_sent_angles, current_angles)

        if not current_angles:
            continue
        if not angle_diff and not rep_changed:
            continue

        payload = {
            "exercise": EXERCISE,
            "rep_count": current_reps,
            "joint_angles": {k: round(v, 1) for k, v in current_angles.items()},
        }
        text_msg = (
            f"[POSE DATA] {json.dumps(payload)}\n"
            "Use this data to coach the user. Only speak if you have a useful cue."
        )
        await session.send(input=text_msg, end_of_turn=True)

        last_sent_angles = current_angles
        last_sent_rep_count = current_reps


async def camera_loop():
    """Main camera + pose-detection loop (runs at ~30 fps)."""
    global latest_frame, latest_angles, latest_rep_count, mic_enabled

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        shutdown_event.set()
        return

    detector = pm.poseDetector()
    count = 0
    direction = 0  # 0 = waiting for full curl, 1 = waiting for release
    pTime = 0

    # Create window
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.moveWindow(WINDOW_NAME, 512, 100)
    cv2.resizeWindow(WINDOW_NAME, 900, 650)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)

    try:
        while not shutdown_event.is_set():
            ret, img = await asyncio.to_thread(cap.read)
            if not ret:
                await asyncio.sleep(0.03)
                continue

            img = cv2.resize(img, (900, 650))

            # --- Pose detection ---
            img = detector.findPose(img, draw=False)
            lmList = detector.findPosition(img, draw=False)

            angles: dict = {}

            if len(lmList) != 0:
                # ---- Exercise-specific logic ----
                if EXERCISE == "bicep_curl":
                    angle = detector.findAngle(img, 12, 14, 16)
                    angles["right_elbow"] = angle

                    per = np.interp(angle, (210, 310), (0, 100))
                    bar = np.interp(angle, (220, 310), (625, 100))

                    color = (255, 0, 255)
                    if per == 100:
                        color = (0, 255, 0)
                        if direction == 0:
                            count += 1
                            direction = 1
                    else:
                        direction = 0

                    # Progress bar
                    cv2.rectangle(img, (800, 100), (825, 625), color, 3)
                    cv2.rectangle(img, (800, int(bar)), (825, 625), color, cv2.FILLED)
                    cv2.putText(img, f'{int(per)} %', (775, 75),
                                cv2.FONT_HERSHEY_PLAIN, 2, color, 4)

                    # Rep counter
                    cv2.rectangle(img, (0, 450), (250, 650), (0, 255, 0), cv2.FILLED)
                    cv2.putText(img, str(int(count)), (45, 625),
                                cv2.FONT_HERSHEY_PLAIN, 15, (255, 0, 0), 25)

                elif EXERCISE == "back_curl":
                    angle = detector.findAngle(img, 12, 24, 26)
                    angles["right_hip"] = angle

                    per = np.interp(angle, (180, 230), (0, 100))
                    bar = np.interp(angle, (180, 230), (650, 100))

                    color = (255, 0, 255)
                    if per == 100:
                        color = (0, 255, 0)
                        if direction == 0:
                            count += 1
                            direction = 1
                    elif per == 0:
                        direction = 0

                    # Progress bar
                    cv2.rectangle(img, (800, 100), (825, 625), color, 3)
                    cv2.rectangle(img, (800, int(bar)), (825, 625), color, cv2.FILLED)
                    cv2.putText(img, f'{int(per)} %', (775, 75),
                                cv2.FONT_HERSHEY_PLAIN, 2, color, 4)

                    # Rep counter
                    cv2.rectangle(img, (0, 450), (250, 650), (0, 255, 0), cv2.FILLED)
                    cv2.putText(img, str(int(count)), (45, 625),
                                cv2.FONT_HERSHEY_PLAIN, 15, (255, 0, 0), 25)

                else:
                    # warrior_pose, cobra_pose, general — compute all major angles
                    angles = compute_general_angles(detector, img)

            # Update shared state
            async with angles_lock:
                latest_angles = angles
                latest_rep_count = count

            # FPS overlay
            cTime = time.time()
            fps = 1 / (cTime - pTime) if pTime else 0
            pTime = cTime
            cv2.putText(img, f'FPS: {int(fps)}', (20, 40),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

            # Exercise label overlay
            label = EXERCISE.replace("_", " ").title()
            cv2.putText(img, f'Exercise: {label}', (20, 75),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)

            # Mic status indicator
            if mic_enabled:
                cv2.circle(img, (870, 30), 12, (0, 255, 0), cv2.FILLED)
                cv2.putText(img, 'MIC ON', (790, 37),
                            cv2.FONT_HERSHEY_PLAIN, 1.4, (0, 255, 0), 2)
            else:
                cv2.circle(img, (870, 30), 12, (0, 0, 255), cv2.FILLED)
                cv2.putText(img, 'MIC OFF', (783, 37),
                            cv2.FONT_HERSHEY_PLAIN, 1.4, (0, 0, 255), 2)
            cv2.putText(img, "Press 'm' to toggle mic", (660, 58),
                        cv2.FONT_HERSHEY_PLAIN, 1.1, (200, 200, 200), 1)

            # Store for frame sender
            latest_frame = img

            cv2.imshow(WINDOW_NAME, img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("[INFO] Quit key pressed.")
                shutdown_event.set()
                raise asyncio.CancelledError()
            elif key == ord('m') or key == ord('M'):
                mic_enabled = not mic_enabled
                status = 'ON' if mic_enabled else 'OFF'
                print(f'[INFO] Mic toggled {status}', flush=True)

            await asyncio.sleep(0.01)  # yield to event loop

    finally:
        cap.release()
        cv2.destroyAllWindows()


# ===================================================================
# Main entry point
# ===================================================================

async def run():
    """Connect to Gemini Live and launch all concurrent tasks."""
    try:
        async with client.aio.live.connect(
            model=MODEL, config=CONFIG
        ) as live_session:
            print(f"[INFO] Connected to Gemini Live. Exercise: {EXERCISE}")
            print("[INFO] Mic starts MUTED — press 'm' to unmute when you want to speak.")
            print(f"[INFO] Audio RMS threshold: {AUDIO_RMS_THRESHOLD}")
            print("[INFO] Webcam + mic streaming. Press 'q' to quit.")

            async with asyncio.TaskGroup() as tg:
                tg.create_task(camera_loop())
                tg.create_task(listen_audio())
                tg.create_task(send_realtime(live_session))
                tg.create_task(receive_audio(live_session))
                tg.create_task(play_audio())
                tg.create_task(send_frames(live_session))
                tg.create_task(send_angle_data(live_session))

    except* asyncio.CancelledError:
        pass
    except* Exception as eg:
        for e in eg.exceptions:
            print(f"[ERROR] {type(e).__name__}: {e}", flush=True)
    finally:
        if audio_stream:
            audio_stream.close()
        pya.terminate()
        cv2.destroyAllWindows()
        print("\n[INFO] Connection closed. Goodbye!")


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
