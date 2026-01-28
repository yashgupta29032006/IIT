import math
import numpy as np

class FeatureExtractor:
    def __init__(self):
        pass

    def calculate_angle(self, p1, p2, p3):
        """
        Calculate angle between three points (x, y).
        p1, p2, p3 are [id, x, y, ...]
        p2 is the vertex.
        """
        x1, y1 = p1[1], p1[2]
        x2, y2 = p2[1], p2[2]
        x3, y3 = p3[1], p3[2]
        
        # Calculate the angle
        angle = math.degrees(math.atan2(y3 - y2, x3 - x2) - 
                             math.atan2(y1 - y2, x1 - x2))
        
        if angle < 0:
            angle += 360
            
        # Treat as internal angle (0-180)?? Usually we want full range or specific normalized logic.
        # Let's simple check:
        # Standard approach:
        return abs(angle)

    def extract_features(self, lm_list):
        """
        Extract meaningful features from landmarks.
        Returns a dictionary or vector of features.
        """
        if not lm_list or len(lm_list) < 33:
            return None
            
        features = {}
        
        # 1. Posture Orientation (Simple bounding box aspect ratio or spine angle)
        # Nose (0) to Mid-Hip
        nose = lm_list[0]
        left_hip = lm_list[23]
        right_hip = lm_list[24]
        mid_hip_x = (left_hip[1] + right_hip[1]) / 2
        mid_hip_y = (left_hip[2] + right_hip[2]) / 2
        
        dy = mid_hip_y - nose[2]
        dx = mid_hip_x - nose[1]
        spine_angle = math.degrees(math.atan2(dy, dx))
        features['spine_angle'] = spine_angle
        
        # 2. Key Joint Angles (useful for classifying bent knees, raised hands)
        # Right Arm (Shoulder 12, Elbow 14, Wrist 16)
        features['right_elbow_angle'] = self.calculate_angle(lm_list[12], lm_list[14], lm_list[16])
        # Left Arm (Shoulder 11, Elbow 13, Wrist 15)
        features['left_elbow_angle'] = self.calculate_angle(lm_list[11], lm_list[13], lm_list[15])
        
        # Knees for Fall/Sitting
        # Right Leg (Hip 24, Knee 26, Ankle 28)
        features['right_knee_angle'] = self.calculate_angle(lm_list[24], lm_list[26], lm_list[28])
        # Left Leg (Hip 23, Knee 25, Ankle 27)
        features['left_knee_angle'] = self.calculate_angle(lm_list[23], lm_list[25], lm_list[27])
        
        # 3. Y-Coordinate of Head vs Hips (Normalized by height)
        # If Head Y is close to Hip Y, person is horizontal (Fall/Lying down)
        # Image coordinates: Y increases downwards.
        # Height approximation
        height_px = abs(lm_list[28][2] - lm_list[0][2]) # roughly ankle to nose
        if height_px == 0: height_px = 1
        
        head_hip_diff = (mid_hip_y - nose[2]) / height_px
        features['verticality'] = head_hip_diff
        
        # 4. Save raw keypoints normalized to hip center (for advanced models)
        # (Omitted implementation for brevity, relying on derived features above)
        
        return features
