import cv2
import json
import time
import base64
from confluent_kafka import Producer

def delivery_report(err, msg):
    if err is not None:
        print(f"Message delivery failed: {err}")
    else:
        pass # Message delivered successfully

def stream_video(video_path="test_video.mp4", stream_id="stream_camera_01"):
    # Initialize Kafka/Redpanda Producer
    p = Producer({'bootstrap.servers': 'localhost:19092', 'client.id': 'video_producer'})
    
    # Open Video Capture (0 for Webcam, or string path to mp4)
    cap = cv2.VideoCapture(video_path)
    print(f"Starting ingestion for {stream_id}...")

    frame_id = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        # Downscale frame for efficient streaming transmission
        print(f"Sending frame {frame_id}...")
        time.sleep(0.03) # Pauses for 30ms to simulate 30 FPS camera speed
        frame = cv2.resize(frame, (640, 480))

        # Encode frame as JPEG to simulate real-world compression
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])

        # Convert to Base64 payload string
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')

        payload = {
            "stream_id": stream_id,
            "frame_id": frame_id,
            "timestamp": time.time(),
            "data": jpg_as_text
        }

        # Produce payload asynchronously to Redpanda topic
        p.produce(
            topic='video-frames',
            key=stream_id,
            value=json.dumps(payload),
            callback=delivery_report
        )
        p.poll(0) # Serve delivery callbacks

        # Throttle to simulate ~30 Frames Per Second
        time.sleep(1 / 30.0)

    cap.release()
    p.flush()

if __name__ == "__main__":
    # If no physical camera is attached, pass a link to an .mp4 file instead of 0
    stream_video(video_path=0, stream_id="stream_camera_01")
