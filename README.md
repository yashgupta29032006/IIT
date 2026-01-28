# Urban Surveillance - Actionable Intelligence Prototype

## Start Here
Run the demo:
```bash
pip install -r requirements.txt
python main.py
```

## Features
- **Real-time Pose Tracking**: High-speed skeleton overlay using MediaPipe.
- **Behavior Analysis**: Detects Falls, Loitering, and Aggressive motion.
- **Privacy First**: No face recognition utilized.
- **Dashboard**: Live risk-scoring and event logging.

## Modules
- `main.py`: Core integration.
- `pose_tracking.py`: Skeleton detection.
- `behavior_analysis.py`: Threat detection logic.