import json
import requests
import paho.mqtt.client as mqtt
import pyttsx3
import multiprocessing

def speak_worker(text):
    """Isolated worker process for speaking text. Avoids freezing the main thread."""
    engine = pyttsx3.init()
    engine.setProperty('rate', 170)
    engine.say(text)
    engine.runAndWait()

# Global reference to the current speech process
current_speech_process = None

def generate_gemma_narration(raw_obstacles):
    """
    Formulates a strict navigational prompt and executes inference
    via the local Ollama Gemma-2B instance.
    """
    # Flatten the structured objects list into a single descriptive string
    item_strings = [f"{obj['item']} {obj['prox']} {obj['pos']}" for obj in raw_obstacles]
    obstacle_context = ", ".join(item_strings)

    # Prompt engineering designed to keep Gemma's response ultra-short and impactful
    prompt = f"""<start_of_turn>user
You are a real-time voice navigation system for a blind user.
Convert the provided telemetry data into a single, direct, natural walking warning.

CONSTRAINTS:
- Maximum length: 8 words.
- Do NOT use filler words (e.g., do NOT say "I see...", "There is a...", "Looking ahead").
- Go straight to the warning.
- Explicitly name the object detected (e.g., "Bus is in front" or "Car on left").
- Prioritize items marked 'very close' over items marked 'ahead'.

Telemetry Data: [{obstacle_context}]
Assistant Speech Sentence:<end_of_turn>
<start_of_turn>model
"""

    try:
        # Send the payload to the local Ollama background server api
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "gemma:2b",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,  # Lower temperature forces highly deterministic safety warnings
                    "stop": ["\n"]
                }
            },
            timeout=2.0
        )
        if response.status_code == 200:
            return response.json().get("response", "").strip()
    except Exception as e:
        # Safety fallback: If the LLM times out or crashes, speak the raw data instead of staying silent
        return f"Warning: {obstacle_context}"

def play_speech(audio_script):
    global current_speech_process
    if current_speech_process and current_speech_process.is_alive():
        print("⚠️ High-priority interruption! Cutting off previous speech...")
        current_speech_process.terminate()
        current_speech_process.join()

    current_speech_process = multiprocessing.Process(target=speak_worker, args=(audio_script,))
    current_speech_process.start()

def on_message(client, userdata, msg):
    """Callback function executed automatically when a new MQTT telemetry packet is received."""
    try:
        payload = json.loads(msg.payload.decode())
        
        if msg.topic == "assistive/spatial_data":
            obstacles = payload.get("obstacles", [])
            if obstacles:
                print(f"📡 Received Spatial Data: {obstacles}")

                # Step A: Generate concise speech phrase via Gemma
                audio_script = generate_gemma_narration(obstacles)
                if audio_script:
                    print(f"🗣️ Gemma Script: \"{audio_script}\"\n")
                    play_speech(audio_script)
                    
        elif msg.topic == "assistive/direct_speech":
            text = payload.get("text")
            if text:
                print(f"🗣️ Direct Speech (VQA): \"{text}\"\n")
                play_speech(text)

    except Exception as e:
        print(f"Error handling network packet: {e}")

def start_server():
    # 2. Setup the MQTT network client listener
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_message = on_message

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            print("Connected to MQTT Broker!")
            # Subscribe to the exact spatial topic designated on the Pi
            client.subscribe("assistive/spatial_data")
            # Subscribe to direct speech topic for VLM integration
            client.subscribe("assistive/direct_speech")
        else:
            print(f"Failed to connect, return code {reason_code}")

    def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
        print("Disconnected from MQTT Broker. Attempting to reconnect...")

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect

    # Connect to the local broker service running on your laptop with retry loop
    while True:
        try:
            client.connect("localhost", 1883, 60)
            break
        except Exception as e:
            print(f"Waiting for local MQTT Broker (mosquitto) to start... Error: {e}")
            import time
            time.sleep(3)

    print("🚀 PC Core Brain Active. Listening for telemetry from Raspberry Pi...")
    # Keep the network listener thread alive indefinitely (automatically handles reconnects)
    client.loop_forever()

if __name__ == "__main__":
    start_server()
