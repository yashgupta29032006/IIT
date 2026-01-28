import cv2
import mediapipe as mp
import numpy as np

class PoseTracker:
    def __init__(self, mode=False, complexity=1, smooth=True, 
                 detection_con=0.5, track_con=0.5):
        """
        Initialize MediaPipe Pose.
        :param mode: Static mode (False for video).
        :param complexity: Model complexity (0, 1, 2). 1 is efficient.
        :param smooth: Smooth landmarks.
        """
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=mode,
            model_complexity=complexity,
            smooth_landmarks=smooth,
            min_detection_confidence=detection_con,
            min_tracking_confidence=track_con
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.next_id = 0
        self.tracks = {} # Simple dictionary to store history if needed

    def find_pose(self, img, draw=True):
        """
        Process rights and detected pose.
        :param img: Input image.
        :param draw: Whether to draw landmarks on the image.
        :return: Processed image, results object.
        """
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(img_rgb)

        if self.results.pose_landmarks:
            if draw:
                self.mp_draw.draw_landmarks(
                    img, 
                    self.results.pose_landmarks, 
                    self.mp_pose.POSE_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2), # Green lines
                    self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)  # Red dots (converted to BGR -> Blue)
                )
        return img, self.results

    def get_landmarks(self, img):
        """
        Extract numerical landmarks from the processed result.
        :return: List of landmarks [id, x, y, z, visibility]
        """
        lm_list = []
        if self.results.pose_landmarks:
            h, w, c = img.shape
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy, lm.z, lm.visibility])
        return lm_list

    def assign_id(self, lm_list, threshold=50):
        """
        Very simple ID tracking based on the proximity of the hip center.
        For a single-person demo, this always returns ID 0 or increments if a new person appears far away 
        (though MP standard only outputs one person).
        
        This method simulates the logic where we'd match against existing tracks.
        """
        # Calculate center of hips (ID 23 and 24)
        if len(lm_list) < 25:
            return 0
        
        left_hip = lm_list[23]
        right_hip = lm_list[24]
        center_x = (left_hip[1] + right_hip[1]) // 2
        center_y = (left_hip[2] + right_hip[2]) // 2
        
        # Simple placeholder for persisting ID logic (Hackathon level)
        # In a real multi-person scenario, we would compute IoU or distance matrix.
        # Since MP Pose is single-person, we return a fixed ID for the "Tracked Subject".
        return 1  # Always ID 1 for the primary subject

    def draw_id(self, img, uid, lm_list):
        if len(lm_list) > 0 and uid is not None:
            # Draw above head (ID 0 is nose, usually good anchor)
            head_x, head_y = lm_list[0][1], lm_list[0][2]
            cv2.putText(img, f"ID: {uid}", (head_x, head_y - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

if __name__ == "__main__":
    from video_ingestion import VideoIngestion
    cap = VideoIngestion(0)
    tracker = PoseTracker()
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame, results = tracker.find_pose(frame)
        lms = tracker.get_landmarks(frame)
        if lms:
            uid = tracker.assign_id(lms)
            tracker.draw_id(frame, uid, lms)
            
        cv2.imshow("Pose Test", frame)
        if cv2.waitKey(1) == ord('q'): break
        
    cap.stop()
    cv2.destroyAllWindows()
