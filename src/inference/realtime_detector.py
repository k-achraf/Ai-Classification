import cv2
import numpy as np
import tensorflow as tf
from typing import Optional, Tuple, List
from pathlib import Path
import logging
from collections import deque
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RealTimeSleepDetector:
    """
    Real-time sleep detection from webcam feed with face detection and temporal smoothing.
    """

    def __init__(
        self,
        model_path: str,
        image_size: Tuple[int, int] = (128, 128),
        threshold: float = 0.5,
        smoothing_window: int = 10,
        use_face_detection: bool = True,
        display_confidence: bool = True,
        display_fps: bool = True
    ):
        """
        Initialize the real-time sleep detector.

        Args:
            model_path: Path to trained model file
            image_size: Target image size for model input
            threshold: Classification threshold for sleep detection
            smoothing_window: Number of frames to average for temporal smoothing
            use_face_detection: Whether to use face detection before inference
            display_confidence: Whether to display confidence score
            display_fps: Whether to display FPS counter
        """
        self.image_size = image_size
        self.threshold = threshold
        self.smoothing_window = smoothing_window
        self.use_face_detection = use_face_detection
        self.display_confidence = display_confidence
        self.display_fps = display_fps

        logger.info(f"Loading model from {model_path}...")
        self.model = tf.keras.models.load_model(model_path)
        logger.info("Model loaded successfully")

        self.predictions_history = deque(maxlen=smoothing_window)

        if self.use_face_detection:
            logger.info("Loading face detector...")
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            if self.face_cascade.empty():
                logger.warning("Failed to load Haar cascade, face detection disabled")
                self.use_face_detection = False

        self.class_names = ['Awake', 'Sleeping']
        self.colors = {
            'Awake': (0, 255, 0),
            'Sleeping': (0, 0, 255),
            'Neutral': (128, 128, 128)
        }

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for model inference.

        Args:
            image: Input image (BGR format)

        Returns:
            Preprocessed image ready for model
        """
        resized = cv2.resize(image, self.image_size)
        normalized = resized.astype(np.float32) / 255.0
        return np.expand_dims(normalized, axis=0)

    def detect_face(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Detect face in image using Haar cascade.

        Args:
            image: Input image

        Returns:
            Face bounding box (x, y, w, h) or None if no face detected
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) > 0:
            return faces[0]
        return None

    def crop_face(self, image: np.ndarray, face_bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Crop face region from image.

        Args:
            image: Input image
            face_bbox: Face bounding box (x, y, w, h)

        Returns:
            Cropped face image
        """
        x, y, w, h = face_bbox
        margin = int(0.2 * max(w, h))
        
        x_start = max(0, x - margin)
        y_start = max(0, y - margin)
        x_end = min(image.shape[1], x + w + margin)
        y_end = min(image.shape[0], y + h + margin)
        
        return image[y_start:y_end, x_start:x_end]

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Predict sleep state from image.

        Args:
            image: Input image

        Returns:
            Tuple of (class_name, confidence)
        """
        preprocessed = self.preprocess_image(image)
        prediction = self.model.predict(preprocessed, verbose=0)[0][0]
        
        self.predictions_history.append(prediction)
        
        smoothed_prediction = np.mean(self.predictions_history)
        
        class_idx = int(smoothed_prediction >= self.threshold)
        class_name = self.class_names[class_idx]
        confidence = smoothed_prediction if class_idx == 1 else 1 - smoothed_prediction
        
        return class_name, confidence

    def draw_overlay(
        self,
        image: np.ndarray,
        class_name: str,
        confidence: float,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        fps: Optional[float] = None
    ) -> np.ndarray:
        """
        Draw detection overlay on image.

        Args:
            image: Input image
            class_name: Predicted class name
            confidence: Confidence score
            face_bbox: Face bounding box if available
            fps: Frames per second

        Returns:
            Image with overlay
        """
        overlay = image.copy()

        if face_bbox is not None:
            x, y, w, h = face_bbox
            color = self.colors.get(class_name, self.colors['Neutral'])
            
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
            
            label_text = f"{class_name}"
            if self.display_confidence:
                label_text += f": {confidence:.2f}"
            
            label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(
                overlay,
                (x, y - label_size[1] - 10),
                (x + label_size[0] + 10, y),
                color,
                -1
            )
            cv2.putText(
                overlay,
                label_text,
                (x + 5, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        else:
            label_text = f"{class_name}"
            if self.display_confidence:
                label_text += f": {confidence:.2f}"
            
            cv2.putText(
                overlay,
                label_text,
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                self.colors.get(class_name, self.colors['Neutral']),
                2
            )

        if self.display_fps and fps is not None:
            fps_text = f"FPS: {fps:.1f}"
            cv2.putText(
                overlay,
                fps_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

        return overlay

    def run(
        self,
        camera_id: int = 0,
        fps_limit: Optional[int] = None,
        skip_frames: int = 0,
        display: bool = True
    ):
        """
        Run real-time detection.

        Args:
            camera_id: Camera device ID
            fps_limit: Optional FPS limit (None for no limit)
            skip_frames: Number of frames to skip between predictions
            display: Whether to display the video feed
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            logger.error(f"Failed to open camera {camera_id}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        logger.info("Starting real-time detection...")
        logger.info(f"Press 'q' to quit")
        logger.info(f"FPS Limit: {fps_limit if fps_limit else 'Unlimited'}")
        logger.info(f"Frame Skip: {skip_frames}")
        logger.info(f"Face Detection: {'Enabled' if self.use_face_detection else 'Disabled'}")
        logger.info(f"Smoothing Window: {self.smoothing_window} frames")

        frame_count = 0
        frame_times = deque(maxlen=30)
        last_time = time.time()
        min_frame_time = 1.0 / fps_limit if fps_limit else 0

        try:
            while True:
                current_time = time.time()
                elapsed = current_time - last_time
                
                if elapsed < min_frame_time:
                    time.sleep(min_frame_time - elapsed)
                
                ret, frame = cap.read()
                
                if not ret:
                    logger.warning("Failed to read frame")
                    break

                frame_count += 1

                if frame_count % (skip_frames + 1) == 0:
                    face_bbox = None
                    
                    if self.use_face_detection:
                        face_bbox = self.detect_face(frame)
                    
                    if face_bbox is not None:
                        face_image = self.crop_face(frame, face_bbox)
                    else:
                        face_image = frame

                    class_name, confidence = self.predict(face_image)
                else:
                    class_name = self.class_names[0]
                    confidence = 0.0
                    face_bbox = None

                fps = 1.0 / (time.time() - last_time) if frame_count > 1 else 0
                frame_times.append(fps)
                avg_fps = np.mean(frame_times)
                
                last_time = time.time()

                if display:
                    overlay = self.draw_overlay(
                        frame,
                        class_name,
                        confidence,
                        face_bbox,
                        avg_fps
                    )
                    
                    cv2.imshow('Sleep Detection', overlay)
                    
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        logger.info("Quitting...")
                        break

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        
        finally:
            cap.release()
            if display:
                cv2.destroyAllWindows()
            
            logger.info(f"Processed {frame_count} frames")
            logger.info(f"Average FPS: {avg_fps:.1f}")


class OptimizedSleepDetector(RealTimeSleepDetector):
    """
    Optimized version of real-time sleep detector with performance enhancements.
    """

    def __init__(
        self,
        model_path: str,
        image_size: Tuple[int, int] = (128, 128),
        threshold: float = 0.5,
        smoothing_window: int = 10,
        use_face_detection: bool = True,
        display_confidence: bool = True,
        display_fps: bool = True,
        resize_factor: float = 0.5
    ):
        """
        Initialize optimized sleep detector.

        Args:
            resize_factor: Factor to resize frame before processing (for speed)
        """
        super().__init__(
            model_path,
            image_size,
            threshold,
            smoothing_window,
            use_face_detection,
            display_confidence,
            display_fps
        )
        self.resize_factor = resize_factor

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Optimized preprocessing with reduced operations.

        Args:
            image: Input image

        Returns:
            Preprocessed image
        """
        if self.resize_factor < 1.0:
            small = cv2.resize(
                image, 
                (0, 0), 
                fx=self.resize_factor, 
                fy=self.resize_factor,
                interpolation=cv2.INTER_AREA
            )
            resized = cv2.resize(small, self.image_size)
        else:
            resized = cv2.resize(image, self.image_size)
        
        normalized = resized.astype(np.float32) / 255.0
        return np.expand_dims(normalized, axis=0)

    def detect_face(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Optimized face detection with reduced processing.

        Args:
            image: Input image

        Returns:
            Face bounding box
        """
        small = cv2.resize(image, (0, 0), fx=0.5, fy=0.5)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=4,
            minSize=(20, 20)
        )

        if len(faces) > 0:
            x, y, w, h = faces[0]
            return (int(x * 2), int(y * 2), int(w * 2), int(h * 2))
        return None

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Optimized prediction with batch processing.

        Args:
            image: Input image

        Returns:
            Tuple of (class_name, confidence)
        """
        preprocessed = self.preprocess_image(image)
        prediction = self.model.predict(preprocessed, verbose=0)[0][0]
        
        self.predictions_history.append(prediction)
        
        smoothed_prediction = np.mean(self.predictions_history)
        
        class_idx = int(smoothed_prediction >= self.threshold)
        class_name = self.class_names[class_idx]
        confidence = smoothed_prediction if class_idx == 1 else 1 - smoothed_prediction
        
        return class_name, confidence


def detect_sleep_webcam(
    model_path: str,
    camera_id: int = 0,
    threshold: float = 0.5,
    smoothing_window: int = 10,
    use_face_detection: bool = True,
    fps_limit: Optional[int] = None,
    optimized: bool = False
):
    """
    Convenience function to run sleep detection from webcam.

    Args:
        model_path: Path to trained model
        camera_id: Camera device ID
        threshold: Classification threshold
        smoothing_window: Number of frames for temporal smoothing
        use_face_detection: Whether to use face detection
        fps_limit: Optional FPS limit
        optimized: Whether to use optimized detector
    """
    if optimized:
        detector = OptimizedSleepDetector(
            model_path=model_path,
            threshold=threshold,
            smoothing_window=smoothing_window,
            use_face_detection=use_face_detection,
            resize_factor=0.5
        )
    else:
        detector = RealTimeSleepDetector(
            model_path=model_path,
            threshold=threshold,
            smoothing_window=smoothing_window,
            use_face_detection=use_face_detection
        )

    detector.run(camera_id=camera_id, fps_limit=fps_limit)


if __name__ == '__main__':
    logger.info("Real-time sleep detection module loaded successfully")
