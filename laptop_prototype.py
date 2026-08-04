import cv2
import json
import time
import paho.mqtt.client as mqtt
from ultralytics import YOLO

# 1. Connect to the Local Laptop's MQTT broker[cite: 1]
# Using VERSION2 to fix the deprecation warning
import threading

class VideoStreamThread:
    """Runs the camera stream on a background thread to eliminate network latency."""
    def __init__(self, src):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.stream.read()
        self.stopped = False

        # Start the background thread
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        # Constantly pull the newest frame in the background
        while not self.stopped:
            if not self.stream.isOpened():
                self.stopped = True
            else:
                self.ret, self.frame = self.stream.read()
            time.sleep(0.01) # Tiny sleep to prevent CPU overload

    def read(self):
        # Return the most recent frame instantly
        return self.ret, self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()

MQTT_BROKER_IP = "127.0.0.1" 
mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2) 
mqtt_client.connect(MQTT_BROKER_IP, 1883, 60) #[cite: 1]

# 2. Load our optimized OpenVINO edge model folder[cite: 1]
model = YOLO("yolo26n_openvino_model/") #[cite: 1]

def test_ip_vision_loop():
    # Insert the IPv4 address from the IP Webcam app screen
    # You MUST add "/video" to the end of the URL for OpenCV to decode the stream properly
    IP_CAMERA_URL = "http://192.0.0.4:8080/video" 
    cap = cv2.VideoCapture(IP_CAMERA_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Force OpenCV to minimize its internal buffer size to prevent network lag
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    last_broadcast_time = 0 #[cite: 1]
    frame_counter = 0 # Counter for skipping frames to improve performance
    
    # TEMPORAL SMOOTHING VARIABLES
    class_history = {}
    REQUIRED_FRAMES = 3 # Object must be seen in 3 consecutive frames to be considered "real"

    # THE "IGNORE LIST"
    # COCO IDs for: person, bicycle, car, motorcycle, bus, truck, chair, couch, dining table
    TARGET_HAZARDS = [0, 1, 2, 3, 5, 7, 56, 57, 60] 

    print("Network Camera active. Scanning environment with strict filters and performance mode...") 

    while cap.isOpened():
        ret, frame = cap.read() #[cite: 1]
        if not ret:
            print("Failed to grab frame. Check your IP stream URL.")
            break

        # SKIP FRAMES TO INCREASE PERFORMANCE
        frame_counter += 1
        if frame_counter % 3 != 0:
            # Skip 2 out of every 3 frames to drastically reduce CPU load
            continue

        h, w, _ = frame.shape #[cite: 1]
        
        # 3. APPLY STRICT FILTERS TO YOLO PREDICTION
        # Stream=True allows continuous generator processing[cite: 1]
        results = model(
            frame, 
            conf=0.60,              # Object must be at least 60% confident
            classes=TARGET_HAZARDS, # Only detect specific walking hazards
            verbose=False, 
            stream=True #[cite: 1]
        ) 
        
        current_frame_objects = {}

        for result in results:
            boxes = result.boxes #[cite: 1]
            for box in boxes:
                coords = box.xyxy.tolist()[0] #[cite: 1]
                label = model.names[int(box.cls.item())] #[cite: 1]

                # Spatial Grid logic[cite: 1]
                x_center = (coords[0] + coords[2]) / 2 #[cite: 1]
                if x_center < (w / 3): #[cite: 1]
                    position = "on your left" #[cite: 1]
                elif x_center < (2 * w / 3): #[cite: 1]
                    position = "directly ahead" #[cite: 1]
                else:
                    position = "on your right" #[cite: 1]

                # Proximity Metric[cite: 1]
                box_height = coords[3] - coords[1] #[cite: 1]
                height_ratio = box_height / h #[cite: 1]
                proximity = "very close" if height_ratio > 0.45 else "ahead" #[cite: 1]

                # Save the latest position and proximity for this specific label in the current frame
                current_frame_objects[label] = {"item": label, "prox": proximity, "pos": position}

                # Visual debugging on laptop screen
                cv2.rectangle(frame, (int(coords[0]), int(coords[1])), (int(coords[2]), int(coords[3])), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {proximity}", (int(coords[0]), int(coords[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 4. TEMPORAL SMOOTHING LOGIC (Glitch Prevention)
        valid_detected_items = []
        
        # Increase the counter for objects seen in this current frame
        for label, details in current_frame_objects.items():
            class_history[label] = class_history.get(label, 0) + 1
            
            # If we have seen it for enough consecutive frames, approve it for the MQTT payload
            if class_history[label] >= REQUIRED_FRAMES:
                valid_detected_items.append(details)
                # Cap the history count so it doesn't grow infinitely while staring at a stationary object
                class_history[label] = REQUIRED_FRAMES 

        # Decrease the counter for objects that disappeared from this frame
        for label in list(class_history.keys()):
            if label not in current_frame_objects:
                class_history[label] -= 1
                # If it hasn't been seen in a while, completely wipe it from memory
                if class_history[label] <= 0:
                    del class_history[label]

        # 5. PUBLISH VALIDATED DATA TO MQTT
        # Send standard scene summaries to the laptop only every 1.5 seconds[cite: 1]
        current_time = time.time() #[cite: 1]
        
        # Only send data if there are VALID objects, and 1.5 seconds have passed
        if valid_detected_items and (current_time - last_broadcast_time > 1.5): #[cite: 1]
            payload = json.dumps({"obstacles": valid_detected_items}) #[cite: 1]
            
            # Publish with QoS=0 for maximum speed
            mqtt_client.publish("assistive/spatial_data", payload, qos=0) 
            last_broadcast_time = current_time #[cite: 1]
            
            # Print the validated payload to the terminal so you can verify the smoothing worked
            print(f"Validated Payload Sent: {payload}")

        cv2.imshow('IP Webcam Prototype', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.stop() #[cite: 1]
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_ip_vision_loop()