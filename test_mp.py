import mediapipe as mp
print(f"MediaPipe file: {mp.__file__}")

try:
    import mediapipe.solutions
    print("mediapipe.solutions imported successfully via top-level")
except ImportError as e:
    print(f"Failed to import mediapipe.solutions: {e}")

try:
    import mediapipe.python.solutions as solutions
    print("mediapipe.python.solutions imported successfully")
except ImportError as e:
    print(f"Failed to import mediapipe.python.solutions: {e}")

try:
    from mediapipe.python.solutions import pose
    print("mediapipe.python.solutions.pose imported successfully")
except ImportError as e:
    print(f"Failed to import mediapipe.python.solutions.pose: {e}")
