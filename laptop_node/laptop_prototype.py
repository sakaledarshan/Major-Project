import cv2
import json
import time
import paho.mqtt.client as mqtt
from ultralytics import YOLO

# 1. Connect to the Local Laptop's MQTT broker[cite: 1]
# Using VERSION2 to fix the deprecation warning
import threading
import requests
import base64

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

    def isOpened(self):
        return self.stream.isOpened()

    def release(self):
        self.stop()

MQTT_BROKER_IP = "127.0.0.1" 
mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2) 

TARGET_OBJECT = None
TRIGGER_VQA_COMMAND = None

def process_vqa(frame, command):
    print(f"\n[VQA] Processing {command} with Moondream...")
    try:
        # Encode frame to base64
        _, buffer = cv2.imencode('.jpg', frame)
        img_str = base64.b64encode(buffer).decode('utf-8')
        
        prompt = "Describe this scene accurately and concisely."
        if command == "VQA_READ":
            prompt = "Read any text in this image."
            
        # Send to Ollama
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "moondream",
                "prompt": prompt,
                "stream": False,
                "images": [img_str]
            },
            timeout=10.0 # VLM takes a bit longer
        )
        if response.status_code == 200:
            text = response.json().get("response", "").strip()
            print(f"[VQA] Result: {text}")
            payload = json.dumps({"text": text})
            mqtt_client.publish("assistive/direct_speech", payload, qos=0)
        else:
            print(f"[VQA] API Error: {response.status_code}")
    except Exception as e:
        print(f"[VQA] Error: {e}")

def on_message(client, userdata, msg):
    global TARGET_OBJECT
    global TRIGGER_VQA_COMMAND
    if msg.topic == "assistive/set_target":
        try:
            payload = json.loads(msg.payload.decode())
            target = payload.get("target")
            if target == "NONE":
                TARGET_OBJECT = None
                print("\n[VOICE] Target tracking disabled.")
            elif target:
                TARGET_OBJECT = target
                print(f"\n[VOICE] New Target Received: {TARGET_OBJECT}")
        except Exception as e:
            print(f"Error parsing target: {e}")
    elif msg.topic == "assistive/vqa_command":
        try:
            payload = json.loads(msg.payload.decode())
            command = payload.get("command")
            if command:
                TRIGGER_VQA_COMMAND = command
                print(f"\n[VOICE] VQA Command Triggered: {command}")
        except Exception as e:
            print(f"Error parsing VQA command: {e}")

mqtt_client.on_message = on_message
mqtt_client.connect(MQTT_BROKER_IP, 1883, 60) #[cite: 1]
mqtt_client.subscribe("assistive/set_target")
mqtt_client.subscribe("assistive/vqa_command")
mqtt_client.loop_start() # Start async network loop

# 2. Load our optimized OpenVINO edge model folder[cite: 1]
model = YOLO("yolo26n.pt") #[cite: 1]

def test_ip_vision_loop():
    # Insert the IPv4 address from the IP Webcam app screen
    # You MUST add "/video" to the end of the URL for OpenCV to decode the stream properly
    IP_CAMERA_URL = "http://192.0.0.4:8080/video" 
    cap = VideoStreamThread(IP_CAMERA_URL)

    last_broadcast_time = 0 #[cite: 1]
    frame_counter = 0 # Counter for skipping frames to improve performance
    
    # TEMPORAL SMOOTHING VARIABLES
    class_history = {}
    REQUIRED_FRAMES = 3 # Object must be seen in 3 consecutive frames to be considered "real"
    
    target_history_count = 0
    last_valid_target_info = None

    # PROXIMITY THRESHOLDS (height_ratio)
    PROXIMITY_THRESHOLDS = {
        "large": 0.60, # person, door, couch, dining table, etc
        "medium": 0.40, # chair, bicycle, motorcycle, etc
        "small": 0.20 # bottle, laptop, backpack, handbag, etc
    }
    
    LARGE_IDS = [0, 2, 5, 7, 57, 60]
    MEDIUM_IDS = [1, 3, 56]
    SMALL_IDS = [24, 26, 39, 63]

    # THE "IGNORE LIST"
    TARGET_HAZARDS = LARGE_IDS + MEDIUM_IDS + SMALL_IDS

    # --- Target-Driven Navigation State ---
    global TARGET_OBJECT
    global TRIGGER_VQA_COMMAND
    target_class_id = None
    last_known_target = None

    print("Network Camera active. Scanning environment with strict filters and performance mode...") 

    untracked_counter = 0

    while cap.isOpened():
        ret, frame = cap.read() #[cite: 1]
        if not ret:
            print("Failed to grab frame. Check your IP stream URL.")
            break

        if TRIGGER_VQA_COMMAND:
            # Spawn thread to process VQA so we don't freeze the camera stream
            threading.Thread(target=process_vqa, args=(frame.copy(), TRIGGER_VQA_COMMAND), daemon=True).start()
            TRIGGER_VQA_COMMAND = None

        # SKIP FRAMES TO INCREASE PERFORMANCE
        frame_counter += 1
        if frame_counter % 3 != 0:
            # Skip 2 out of every 3 frames to drastically reduce CPU load
            continue

        # Check if the global TARGET_OBJECT has been updated via Voice Command
        global TARGET_OBJECT
        if TARGET_OBJECT != last_known_target:
            last_known_target = TARGET_OBJECT
            target_class_id = None
            if TARGET_OBJECT:
                for class_id, class_name in model.names.items():
                    if class_name == TARGET_OBJECT:
                        target_class_id = class_id
                        break
                
                if target_class_id is not None:
                    print(f"Target Mode Active: Seeking '{TARGET_OBJECT}' (Class ID {target_class_id})")
                    if target_class_id not in TARGET_HAZARDS:
                        TARGET_HAZARDS.append(target_class_id)
                else:
                    print(f"Warning: Target '{TARGET_OBJECT}' not found in model classes. Reverting to normal mode.")
                    TARGET_OBJECT = None
                    last_known_target = None

        h, w, _ = frame.shape #[cite: 1]
        
        # 3. APPLY STRICT FILTERS TO YOLO PREDICTION WITH TRACKING
        # Stream=True allows continuous generator processing[cite: 1]
        results = model.track(
            frame, 
            persist=True,        # Keep tracking objects between frames
            tracker="bytetrack.yaml", # Use ByteTrack for maximum speed
            conf=0.45,           # Lowered confidence slightly to help detect objects that are very close/partially cut off
            classes=TARGET_HAZARDS, # Only detect specific walking hazards
            verbose=False, 
            stream=True #[cite: 1]
        ) 
        
        current_frame_objects = {}
        target_in_frame = None

        for result in results:
            boxes = result.boxes #[cite: 1]
            for box in boxes:
                coords = box.xyxy.tolist()[0] #[cite: 1]
                cls_id = int(box.cls.item())
                label = model.names[cls_id] #[cite: 1]

                # Get tracking ID, fallback to generating one if tracker hasn't locked yet
                if box.id is not None:
                    track_id = int(box.id.item())
                    object_key = f"{label}_{track_id}"
                else:
                    untracked_counter = (untracked_counter + 1) % 1000
                    object_key = f"{label}_untracked_{untracked_counter}"

                # Spatial Grid logic[cite: 1]
                x_center = (coords[0] + coords[2]) / 2 #[cite: 1]
                if x_center < (w / 3): #[cite: 1]
                    position = "on your left" #[cite: 1]
                elif x_center < (2 * w / 3): #[cite: 1]
                    position = "directly ahead" #[cite: 1]
                else:
                    position = "on your right" #[cite: 1]

                # Class-Specific Proximity Metric
                box_height = coords[3] - coords[1] #[cite: 1]
                height_ratio = box_height / h #[cite: 1]
                
                if cls_id in LARGE_IDS:
                    threshold = PROXIMITY_THRESHOLDS["large"]
                elif cls_id in SMALL_IDS:
                    threshold = PROXIMITY_THRESHOLDS["small"]
                else:
                    threshold = PROXIMITY_THRESHOLDS["medium"]

                proximity = "very close" if height_ratio > threshold else "ahead"

                # Danger Priority Score
                score = 0
                if proximity == "very close":
                    score += 10
                else:
                    score += 5
                
                if position == "directly ahead":
                    score += 5
                else:
                    score += 2

                if TARGET_OBJECT and cls_id == target_class_id:
                    # Target-specific logic (Visual Servoing)
                    if height_ratio > 0.60: # Target takes up most of screen
                        nav_command = "target reached"
                    elif position == "on your left":
                        nav_command = "turn left"
                    elif position == "on your right":
                        nav_command = "turn right"
                    else:
                        nav_command = "walk forward"
                    
                    target_in_frame = {
                        "target": TARGET_OBJECT,
                        "command": nav_command,
                        "status": "reached" if nav_command == "target reached" else "seeking"
                    }
                    
                    # Visual debugging for target (Blue box)
                    cv2.rectangle(frame, (int(coords[0]), int(coords[1])), (int(coords[2]), int(coords[3])), (255, 0, 0), 3)
                    cv2.putText(frame, f"TARGET: {nav_command.upper()}", (int(coords[0]), int(coords[1]) - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                else:
                    # Normal Hazard Logic
                    # Save the latest position and proximity using the unique object key
                    current_frame_objects[object_key] = {
                        "item": label, 
                        "prox": proximity, 
                        "pos": position,
                        "score": score
                    }
    
                    # Visual debugging on laptop screen (Green box)
                    cv2.rectangle(frame, (int(coords[0]), int(coords[1])), (int(coords[2]), int(coords[3])), (0, 255, 0), 2)
                    cv2.putText(frame, f"{object_key} {proximity} ({score})", (int(coords[0]), int(coords[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 4. TEMPORAL SMOOTHING LOGIC (Glitch Prevention)
        valid_detected_items = []
        
        # Smooth the target commands
        if target_in_frame:
            target_history_count = min(REQUIRED_FRAMES, target_history_count + 1)
            last_valid_target_info = target_in_frame
        else:
            target_history_count -= 1
            if target_history_count <= 0:
                target_history_count = 0
                last_valid_target_info = None
        
        # Increase the counter for objects seen in this current frame
        for obj_key, details in current_frame_objects.items():
            class_history[obj_key] = class_history.get(obj_key, 0) + 1
            
            # If we have seen it for enough consecutive frames, approve it for the MQTT payload
            if class_history[obj_key] >= REQUIRED_FRAMES:
                valid_detected_items.append(details)
                # Cap the history count so it doesn't grow infinitely while staring at a stationary object
                class_history[obj_key] = REQUIRED_FRAMES 

        # Decrease the counter for objects that disappeared from this frame
        for obj_key in list(class_history.keys()):
            if obj_key not in current_frame_objects:
                class_history[obj_key] -= 1
                # If it hasn't been seen in a while, completely wipe it from memory
                if class_history[obj_key] <= 0:
                    del class_history[obj_key]

        # 5. PUBLISH VALIDATED DATA TO MQTT
        # Send standard scene summaries to the laptop only every 1.5 seconds[cite: 1]
        current_time = time.time() #[cite: 1]
        
        # Only send data if there are VALID objects or we are in Target Mode, and 1.5 seconds have passed
        has_data = bool(valid_detected_items) or (TARGET_OBJECT is not None)
        if has_data and (current_time - last_broadcast_time > 1.5): #[cite: 1]
            payload_dict = {}

            # Add navigation commands if Target Mode is active
            if TARGET_OBJECT:
                if target_history_count >= REQUIRED_FRAMES and last_valid_target_info:
                    payload_dict["navigation"] = last_valid_target_info
                else:
                    payload_dict["navigation"] = {
                        "target": TARGET_OBJECT,
                        "command": "scanning",
                        "status": "scanning"
                    }

            # Add obstacles if any
            if valid_detected_items:
                # Sort by danger score (descending) and take top 2
                sorted_items = sorted(valid_detected_items, key=lambda x: x["score"], reverse=True)
                top_hazards = sorted_items[:2]
                
                # Remove the internal 'score' key before sending payload
                for hazard in top_hazards:
                    hazard.pop("score", None)

                payload_dict["obstacles"] = top_hazards
            else:
                if TARGET_OBJECT:
                    payload_dict["obstacles"] = []

            if "obstacles" in payload_dict or "navigation" in payload_dict:
                payload = json.dumps(payload_dict) #[cite: 1]
                
                # Publish with QoS=0 for maximum speed
                mqtt_client.publish("assistive/spatial_data", payload, qos=0) 
                last_broadcast_time = current_time #[cite: 1]
                
                # Print the validated payload to the terminal so you can verify the smoothing worked
                print(f"Validated Payload Sent: {payload}")

        cv2.imshow('IP Webcam Prototype', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release() #[cite: 1]
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_ip_vision_loop()