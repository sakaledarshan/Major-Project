import os
import sys
import json
import queue
import urllib.request
import zipfile
import threading
import paho.mqtt.client as mqtt

# Ensure prerequisites are installed
try:
    import sounddevice as sd
    from vosk import Model, KaldiRecognizer
except ImportError:
    print("Please install dependencies: pip install vosk sounddevice")
    sys.exit(1)

# 1. Setup MQTT
MQTT_BROKER_IP = "127.0.0.1"
mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
try:
    mqtt_client.connect(MQTT_BROKER_IP, 1883, 60)
    mqtt_client.loop_start()
except Exception as e:
    print(f"MQTT Connection failed: {e}")
    sys.exit(1)

# 2. Vosk Model Management
MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"

if not os.path.exists(MODEL_NAME):
    print(f"Vosk model not found. Downloading {MODEL_NAME} (approx 40MB)...")
    urllib.request.urlretrieve(MODEL_URL, f"{MODEL_NAME}.zip")
    print("Extracting model...")
    with zipfile.ZipFile(f"{MODEL_NAME}.zip", 'r') as zip_ref:
        zip_ref.extractall(".")
    os.remove(f"{MODEL_NAME}.zip")
    print("Model downloaded successfully!")

model = Model(MODEL_NAME)
q = queue.Queue()

def audio_callback(indata, frames, time, status):
    """This is called for each audio block."""
    if status:
        print(status, file=sys.stderr)
    q.put(bytes(indata))

def extract_target(text):
    """Simple NLP to extract the target object from the command."""
    text = text.lower()
    
    # Handle VQA commands
    if "describe scene" in text or "what is around" in text:
        return "VQA_DESCRIBE"
    if "read text" in text or "read this" in text:
        return "VQA_READ"
    
    # Handle cancellation
    if "stop" in text or "cancel" in text or "clear target" in text:
        return "NONE"
        
    wake_words = ["find a", "find", "navigate to", "where is the", "where is a", "seek"]
    for wake in wake_words:
        if wake in text:
            # Extract whatever comes after the wake word
            target_str = text.split(wake)[1].strip()
            # If there are multiple words, take the first one (e.g., "chair please" -> "chair")
            if target_str:
                return target_str.split()[0]
    return None

def main():
    print("🎙️ Offline Voice Command Node Active (Vosk).")
    print("Say something like 'find a chair', 'navigate to door', or 'stop'.")
    
    # 16000 Hz is the standard for Vosk models
    samplerate = 16000
    
    try:
        with sd.RawInputStream(samplerate=samplerate, blocksize=8000, device=None,
                               dtype='int16', channels=1, callback=audio_callback):
            
            rec = KaldiRecognizer(model, samplerate)
            while True:
                data = q.get()
                if rec.AcceptWaveform(data):
                    # We got a complete phrase
                    result = json.loads(rec.Result())
                    text = result.get("text", "")
                    
                    if text:
                        print(f"Recognized: '{text}'")
                        target = extract_target(text)
                        
                        if target:
                            if target in ["VQA_DESCRIBE", "VQA_READ"]:
                                print(f"📸 VQA Command Detected: {target}")
                                payload = json.dumps({"command": target})
                                mqtt_client.publish("assistive/vqa_command", payload, qos=0)
                            else:
                                print(f"🎯 Target Extracted: {target.upper()}")
                                # Send via MQTT
                                payload = json.dumps({"target": target})
                                mqtt_client.publish("assistive/set_target", payload, qos=0)
                            
    except KeyboardInterrupt:
        print("\nStopping Voice Node...")
    except Exception as e:
        print(f"Audio Error: {e}")

if __name__ == "__main__":
    main()
