import face_recognition
import cv2
import pickle
from pathlib import Path

# Path to the directory where you want to save encodings
ENCODINGS_DIR = Path("zeyad1211/face_recognition_system/encodings")
# Create the directory if it doesn't exist
ENCODINGS_DIR.mkdir(exist_ok=True)
# Path to the file where you will save the encodings
DEFAULT_ENCODINGS_PATH = ENCODINGS_DIR / "encodings.pkl"

# Create a folder for training images
Path("zeyad1211/face_recognition_system/training").mkdir(exist_ok=True)

def encode_known_faces(model="hog", encodings_location=DEFAULT_ENCODINGS_PATH):
    names = []
    encodings = []
    for filepath in Path("zeyad1211/face_recognition_system/training").glob("*/*"):
        name = filepath.parent.name
        image = face_recognition.load_image_file(filepath)
        face_locations = face_recognition.face_locations(image, model=model)
        face_encodings = face_recognition.face_encodings(image, face_locations)
        
        for encoding in face_encodings:
            names.append(name)
            encodings.append(encoding)

    name_encodings = {"names": names, "encodings": encodings}
    # Now, `encodings_location` is a valid file path, not a directory
    with encodings_location.open(mode="wb") as f:
        pickle.dump(name_encodings, f)
    
    print("Encodings saved successfully!")

# To run this, place a few images of each person in `training/person_name/`
# For example: `training/obama/obama1.jpg`, `training/obama/obama2.jpg`, etc.
if __name__ == "__main__":
    encode_known_faces()
