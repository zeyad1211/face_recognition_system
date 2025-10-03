import cv2
import face_recognition
import pickle
from pathlib import Path

# Path to the saved encodings
DEFAULT_ENCODINGS_PATH = Path("zeyad1211/face_recognition_system/encodings") / "encodings.pkl"

def run_recognition():
    # Load the pre-calculated encodings
    with DEFAULT_ENCODINGS_PATH.open(mode="rb") as f:
        loaded_encodings = pickle.load(f)
    
    # Access the default webcam (change 0 to 1 for external webcams)
    video_capture = cv2.VideoCapture(0)
    
    while True:
        # Capture a single frame
        ret, frame = video_capture.read()
        if not ret:
            break

        # Find all faces and their encodings in the current frame
        face_locations = face_recognition.face_locations(frame)
        face_encodings = face_recognition.face_encodings(frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Compare the face with the known faces
            matches = face_recognition.compare_faces(loaded_encodings["encodings"], face_encoding)
            name = "Unknown"

            if True in matches:
                first_match_index = matches.index(True)
                name = loaded_encodings["names"][first_match_index]
            
            # Draw a box around the face and label it
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

        # Display the resulting image
        cv2.imshow('Video', frame)

        # Break the loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release the camera and close all windows
    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_recognition()

