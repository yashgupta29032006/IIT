import cv2
import time
import sys
from video_ingestion import VideoIngestion
from pose_tracking import PoseTracker
from feature_extraction import FeatureExtractor
from behavior_analysis import BehaviorModel
from alert_system import AlertSystem

def plot_dashboard(img, alerts, fps):
    """
    Draw a cyberpunk/modern dashboard overlay.
    """
    h, w, c = img.shape
    
    # 1. Header Bar
    cv2.rectangle(img, (0, 0), (w, 60), (0, 0, 0), -1)
    cv2.putText(img, "URBAN SURVEILLANCE AI", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(img, f"FPS: {int(fps)}", (w - 150, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # 2. Alert Panel
    if alerts:
        start_y = 90
        for alert in alerts:
            color = (0, 165, 255) # Orange
            if alert['type'] == 'Fall Detected': color = (0, 0, 255) # Red
            if alert['type'] == 'Aggressive': color = (0, 0, 255)
            
            # Backplate for alert
            cv2.rectangle(img, (10, start_y - 25), (400, start_y + 10), (0, 0, 0), -1)
            cv2.putText(img, alert['msg'], (20, start_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            start_y += 40
            
    # 3. Status Footer
    cv2.rectangle(img, (0, h-30), (w, h), (0, 0, 0), -1)
    cv2.putText(img, "System Status: ONLINE | Recording: ACTIVE | Privacy Mode: ENABLED", (20, h-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

def main():
    # Configuration
    SOURCE = 0 # Use 0 for webcam, or "video.mp4"
    WIDTH = 1280
    HEIGHT = 720
    
    print("[INFO] Initializing modules...")
    video = VideoIngestion(SOURCE, WIDTH, HEIGHT)
    tracker = PoseTracker()
    extractor = FeatureExtractor()
    behavior_model = BehaviorModel()
    alert_sys = AlertSystem()
    
    print("[INFO] Starting video stream...")
    video.start()
    
    try:
        while True:
            success, frame = video.read()
            if not success:
                print("[INFO] Video ended or failed.")
                break
                
            # 1. Pose Tracking
            # Note: tracker.find_pose modifies frame in-place if draw=True
            frame, results = tracker.find_pose(frame, draw=True)
            
            # 2. Extract Data
            lm_list = tracker.get_landmarks(frame)
            
            if lm_list:
                # 3. ID Assignment (Simplified for prototype)
                uid = tracker.assign_id(lm_list)
                tracker.draw_id(frame, uid, lm_list)
                
                # 4. Feature Extraction
                features = extractor.extract_features(lm_list)
                
                if features:
                    # Center hip for tracking history
                    mid_hip_x = (lm_list[23][1] + lm_list[24][1]) / 2
                    mid_hip_y = (lm_list[23][2] + lm_list[24][2]) / 2
                    
                    # 5. Behavior Analysis
                    status, conf = behavior_model.predict(uid, features, mid_hip_x, mid_hip_y)
                    
                    # 6. Trigger Alerts
                    alert_sys.trigger(uid, status, conf)
                    
                    # Draw Status on Person
                    if status != "Normal":
                        cv2.putText(frame, status, (int(mid_hip_x), int(mid_hip_y)), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # 7. Dashboard Overlay
            active_alerts = alert_sys.get_active_alerts()
            plot_dashboard(frame, active_alerts, video.get_fps())
            
            # Show Frame
            cv2.imshow("Smart City Intelligence Dashboard", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] Quitting...")
                break
                
    except KeyboardInterrupt:
        print("[INFO] Interrupted.")
    finally:
        video.stop()
        cv2.destroyAllWindows()
        print("[INFO] System Shutdown.")

if __name__ == "__main__":
    main()
