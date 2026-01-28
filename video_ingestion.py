import cv2
import time
import threading

class VideoIngestion:
    def __init__(self, source=0, width=640, height=480):
        """
        Initialize the video ingestion module.
        :param source: 0 for webcam, or path to video file.
        :param width: Target width (if resizing).
        :param height: Target height (if resizing).
        """
        self.source = source
        self.cap = cv2.VideoCapture(source)
        
        # Set resolution if it's a webcam
        if isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            
        self.width = width
        self.height = height
        self.stopped = False
        self.frame = None
        self.ret = False
        
        # FPS calculation
        self.prev_time = 0
        self.fps = 0

    def start(self):
        """Start the thread to read frames from the video stream."""
        # For simplicity in this prototype, we'll keep it synchronous for now 
        # to ensure frame syncing, but structure allows threading if needed.
        # If we need higher FPS, we can use a separate thread for capture.
        if not self.cap.isOpened():
            print(f"Error: Could not open video source {self.source}")
            return self
        return self

    def read(self):
        """Read a single frame from the stream."""
        if self.stopped:
            return False, None
            
        ret, frame = self.cap.read()
        if not ret:
            self.stop()
            return False, None
            
        # Resize for consistent processing speed
        # aspect ratio preservation can be added here if needed
        frame = cv2.resize(frame, (self.width, self.height))
        
        # Calculate FPS
        curr_time = time.time()
        self.fps = 1 / (curr_time - self.prev_time) if self.prev_time > 0 else 0
        self.prev_time = curr_time
        
        return True, frame

    def get_fps(self):
        return self.fps

    def stop(self):
        self.stopped = True
        if self.cap.isOpened():
            self.cap.release()

if __name__ == "__main__":
    # Test the module
    stream = VideoIngestion(0)
    stream.start()
    
    while True:
        ret, frame = stream.read()
        if not ret:
            break
            
        cv2.putText(frame, f"FPS: {int(stream.get_fps())}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Video Test", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    stream.stop()
    cv2.destroyAllWindows()
