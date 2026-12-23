import cv2

# Load Haar Cascade Classifier
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# Function to detect faces
def detect_face(img):
    # Create a copy of the image
    face_img = img.copy()

    # Convert image to grayscale (recommended for Haar Cascade)
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    # Detect faces
    face_rects = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    # Draw rectangle around detected faces
    for (x, y, w, h) in face_rects:
        cv2.rectangle(
            face_img,
            (x, y),
            (x + w, y + h),
            (255, 255, 255),
            2
        )

    return face_img


# Open webcam
cap = cv2.VideoCapture(0)

# Check if webcam opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    # Read frame from webcam
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame.")
        break

    # Detect faces
    frame = detect_face(frame)

    # Display output
    cv2.imshow("Video Face Detection", frame)

    # Press ESC to exit
    c = cv2.waitKey(1)
    if c == 27:
        break

# Release resources
cap.release()
cv2.destroyAllWindows()