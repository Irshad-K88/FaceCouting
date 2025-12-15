import cv2
import mediapipe as mp
import numpy as np

class SmallFaceCounter:
    def __init__(self, min_detection_confidence=0.4, model_selection=0):
        """
        Initialize MediaPipe Face Detection
        model_selection: 0 for short-range (2m), 1 for full-range (5m) - better for small faces
        """
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize face detection with parameters optimized for small faces
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=model_selection,  # 1 for full-range (better for small faces)
            min_detection_confidence=min_detection_confidence
        )
        
        # Custom drawing specs for better visibility
        self.drawing_spec = self.mp_drawing.DrawingSpec(
            color=(0, 255, 0),  # Green color
            thickness=1,
            circle_radius=1
        )
        
    def detect_faces(self, image):
        """Detect faces in an image and return count and annotated image"""
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image
        results = self.face_detection.process(rgb_image)
        
        face_count = 0
        annotated_image = image.copy()
        
        if results.detections:
            face_count = len(results.detections)
            
            # Draw face detections
            for detection in results.detections:
                self.mp_drawing.draw_detection(
                    annotated_image, 
                    detection,
                    self.drawing_spec
                )
                
                # Get bounding box and display confidence
                bbox = detection.location_data.relative_bounding_box
                confidence = detection.score[0]
                
                # Convert relative coordinates to absolute
                h, w, _ = image.shape
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                box_w = int(bbox.width * w)
                box_h = int(bbox.height * h)
                
                # Display confidence near the face
                cv2.putText(annotated_image, f'{confidence:.2f}', 
                           (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.5, (255, 255, 0), 1)
                
                # Display face size info for small faces
                face_area = box_w * box_h
                image_area = w * h
                area_ratio = (face_area / image_area) * 100
                
                if area_ratio < 1.0:  # Considered small face
                    cv2.putText(annotated_image, f'Small: {area_ratio:.1f}%', 
                               (x, y - 25), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.4, (0, 255, 255), 1)
        
        return annotated_image, face_count
    
    def count_faces_image(self, image_path):
        """Count faces in a single image"""
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Error: Could not load image from {image_path}")
            return
        
        # Resize image if too large for better processing
        h, w = image.shape[:2]
        if w > 1200:
            scale = 1200 / w
            new_w = 1200
            new_h = int(h * scale)
            image = cv2.resize(image, (new_w, new_h))
        
        annotated_image, face_count = self.detect_faces(image)
        
        # Display results
        cv2.putText(annotated_image, f'Faces: {face_count}', (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Face Detection - Image', annotated_image)
        print(f"📊 Faces detected: {face_count}")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        return face_count
    
    def count_faces_realtime(self):
        """Real-time face counting from webcam with small face detection"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Could not open camera")
            return
        
        print("🎥 Camera started. Press 'q' to quit, 's' to save snapshot")
        print("🔍 Looking for small faces...")
        
        # Variables for FPS calculation
        prev_time = 0
        fps = 0
        
        small_face_threshold = 0.5  # Percentage of image area to consider as small face
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Calculate FPS
            current_time = cv2.getTickCount()
            if prev_time:
                fps = cv2.getTickFrequency() / (current_time - prev_time)
            prev_time = current_time
            
            # Detect faces
            annotated_frame, face_count = self.detect_faces(frame)
            
            # Count small faces
            small_face_count = 0
            h, w = frame.shape[:2]
            image_area = w * h
            
            if hasattr(self, 'last_detections'):
                for detection in self.last_detections:
                    bbox = detection.location_data.relative_bounding_box
                    face_area = (bbox.width * w) * (bbox.height * h)
                    area_ratio = (face_area / image_area) * 100
                    
                    if area_ratio < small_face_threshold:
                        small_face_count += 1
            
            # Display information on frame
            cv2.putText(annotated_frame, f'Faces: {face_count}', (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.putText(annotated_frame, f'Small Faces: {small_face_count}', (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.putText(annotated_frame, f'FPS: {fps:.1f}', (20, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.putText(annotated_frame, "Press 'q' to quit, 's' to save", 
                       (20, annotated_frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow('Small Face Counter - Real Time', annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save snapshot
                import time
                timestamp = int(time.time())
                filename = f"face_snapshot_{timestamp}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"📸 Saved snapshot as {filename}")
            
            # Store detections for small face analysis in next frame
            self.last_detections = self.face_detection.process(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ).detections
        
        cap.release()
        cv2.destroyAllWindows()

def enhance_small_faces(image):
    """Optional function to enhance small faces using image processing"""
    # Apply sharpening filter to enhance small face details
    kernel = np.array([[-1, -1, -1],
                       [-1, 9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(image, -1, kernel)
    
    # Increase contrast
    lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0).apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    return enhanced

def main():
    print("🤖 Small Face Counter using MediaPipe")
    print("=" * 50)
    
    # Initialize face counter with parameters optimized for small faces
    face_counter = SmallFaceCounter(
        min_detection_confidence=0.3,  # Lower confidence for better small face detection
        model_selection=1  # Full-range model for better small face detection
    )
    
    while True:
        print("\nOptions:")
        print("1. Count faces in image")
        print("2. Real-time face counting")
        print("3. Exit")
        
        choice = input("Choose option (1-3): ").strip()
        
        if choice == '1':
            image_path = input("Enter image path: ").strip()
            face_count = face_counter.count_faces_image(image_path)
            if face_count is not None:
                print(f"✅ Total faces detected: {face_count}")
        
        elif choice == '2':
            print("Starting real-time face detection...")
            print("Tip: Move closer/further to test small face detection")
            face_counter.count_faces_realtime()
        
        elif choice == '3':
            print("👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    main()