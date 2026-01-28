import time

class AlertSystem:
    def __init__(self):
        self.alerts = [] # List of active alerts
        self.active_cooldowns = {} # {uid_behavior: last_alert_time}
        self.COOLDOWN_TIME = 3.0 # Seconds before re-triggering audio/log for same event

    def trigger(self, uid, behavior, confidence):
        """
        Trigger an alert if conditions met.
        """
        if behavior == "Normal" or confidence < 0.6:
            return None

        key = f"{uid}_{behavior}"
        now = time.time()
        
        if key in self.active_cooldowns:
            if now - self.active_cooldowns[key] < self.COOLDOWN_TIME:
                return None # Cooldown active, don't spam
        
        self.active_cooldowns[key] = now
        
        alert_msg = f"ALERT: User {uid} -> {behavior} ({int(confidence*100)}%)"
        print(alert_msg) # Log to console
        
        # Add to display queue
        self.alerts.append({
            'msg': alert_msg,
            'time': now,
            'type': behavior
        })
        
        return alert_msg

    def get_active_alerts(self):
        """
        Get alerts to display on screen (fade out after 3 seconds).
        """
        now = time.time()
        self.alerts = [a for a in self.alerts if now - a['time'] < 5.0]
        return self.alerts
