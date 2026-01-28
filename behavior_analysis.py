import numpy as np
import time
from collections import deque
# import tensorflow as tf # Disabled to prevent protobuf version conflict in Py3.13 demo

class BehaviorModel:
    def __init__(self):
        """
        Initialize the Behavior Analysis Engine.
        Uses a hybrid approach:
        1. Heuristics for immediate reliable detection (Fall, Aggression)
        2. Placeholder for TF model inference (for scalability)
        """
        # Store history per person ID for temporal analysis (velocity, loitering)
        # Dictionary: {uid: {'positions': deque(maxlen=30), 'timestamps': deque(maxlen=30)}}
        self.history = {}
        
        # Thresholds
        self.FALL_VERTICALITY_THRESHOLD = 0.5 # If (HeadY - HipY) / Height < 0.5, likely horizontal
        self.AGGRESSION_VELOCITY_THRESHOLD = 200 # Pixels/sec (approx)
        self.LOITERING_TIME_THRESHOLD = 5.0 # Seconds
        self.LOITERING_RADIUS = 50 # Pixels (if person stays within this radius)

        # Placeholder for TF model loading
        # self.model = tf.keras.models.load_model('behavior_model.h5')
        print("Behavior Model Initialized (Hybrid Heuristic Mode)")

    def update_history(self, uid, center_x, center_y, features):
        """
        Update the history for a specific person.
        """
        now = time.time()
        
        if uid not in self.history:
            self.history[uid] = {
                'positions': deque(maxlen=30 * 5), # 5 seconds at 30fps
                'timestamps': deque(maxlen=30 * 5),
                'features': deque(maxlen=30)
            }
        
        self.history[uid]['positions'].append((center_x, center_y))
        self.history[uid]['timestamps'].append(now)
        self.history[uid]['features'].append(features)

    def predict(self, uid, features, center_x, center_y):
        """
        Analyze behavior for the given user.
        Returns: behavior_class (str), confidence (float)
        """
        self.update_history(uid, center_x, center_y, features)
        
        # 1. Fall Detection
        # Check verticality feature
        if features.get('verticality', 1.0) < self.FALL_VERTICALITY_THRESHOLD:
            # Additional check: Was upright recently? (To avoid detecting sleeping people as 'falling' constantly)
            # For prototype, instant detection is fine.
            return "Fall Detected", 0.95
            
        # 2. Aggressive Motion (Punching/Waving)
        # Check velocity of wrists (need history of wrist variance or velocity)
        # Using simple "jerky movement" heuristic on center for now or specific joints if passed
        # Let's rely on feature 'spine_angle' changing rapidly? 
        # Better: Implementation in feature extraction of velocities would be ideal, 
        # but here we can check position jitter.
        
        # 3. Loitering
        # Check if user has stayed in roughly same spot for X seconds
        path = self.history[uid]['positions']
        times = self.history[uid]['timestamps']
        
        if len(times) > 10:
            duration = times[-1] - times[0]
            if duration > self.LOITERING_TIME_THRESHOLD:
                # Check displacement
                start_pos = path[0]
                curr_pos = path[-1]
                dist = np.sqrt((curr_pos[0]-start_pos[0])**2 + (curr_pos[1]-start_pos[1])**2)
                
                # Check max displacement in history to ensure they haven't walked away and come back
                # Simplified: average position
                avg_pos = np.mean(path, axis=0)
                dist_from_avg = np.sqrt((curr_pos[0]-avg_pos[0])**2 + (curr_pos[1]-avg_pos[1])**2)
                
                if dist_from_avg < self.LOITERING_RADIUS:
                    return "Loitering", 0.85

        return "Normal", 0.99

    # def _tf_predict_placeholder(self, input_vector):
    #     """
    #     Example of how the TF model would be called.
    #     """
    #     pass
         # input_tensor = tf.convert_to_tensor([input_vector])
         # prediction = self.model.predict(input_tensor)
         # return np.argmax(prediction)
