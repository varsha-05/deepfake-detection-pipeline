import json
import base64
import numpy as np
import cv2
import redis
import ray
import torch
import torch.nn as nn
import time
from confluent_kafka import Consumer, KafkaError

# Define a lightweight MesoNet-like Model for Fake/Real Classification
class MesoNetLight(nn.Module):
    def __init__(self):
        super(MesoNetLight, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Linear(16 * 120 * 160, 1) # Matches 640x480 input size after maxpools

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return torch.sigmoid(self.classifier(x))


# Define a Ray Actor to manage distributed Model Inference statefully
@ray.remote(num_gpus=0) # Change to num_gpus=1 if running on a machine with a GPU
class InferenceWorker:
    def __init__(self):
        # Initialize Deep Learning Model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MesoNetLight().to(self.device)
        self.model.eval()
        
        # Optimize model execution layout (Simulates TensorRT-like compiler optimizations)
       # self.model = torch.compile(self.model)
        
        # Initialize Redis Sink client connection
        self.redis_client = redis.Redis(host='localhost', port=6379, db=0)

    def process_frame(self, payload):   
        # Decode image array out of the streaming format
        img_bytes = base64.b64decode(payload['data'])
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        # Preprocess frame dimensions to match tensor structures
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0).to(self.device)
        img_tensor /= 255.0 # Normalize pixel gradients

        with torch.no_grad():
            prediction = self.model(img_tensor).item()

        # Classify output prediction metric 
        label = "Real" if prediction > 0.5 else "Fake/Deepfake"
        latency = (ray.utils.get_cuda_device_info(0) if torch.cuda.is_available() else "CPU Execution")

        # Save results directly to Redis as an atomic hash map entry
        redis_key = f"analytics:{payload['stream_id']}"
        state_payload = {
            "latest_frame_id": payload['frame_id'],
            "score": round(prediction, 4),
            "classification": label,
            "pipeline_ingest_latency_ms": round((time.time() - payload['timestamp']) * 1000, 2)}
        self.redis_client.hset(redis_key, mapping=state_payload)
        return f"Processed {payload['stream_id']} Frame #{payload['frame_id']}: Result = {label}"


def run_pipeline():
    ray.init() # Initialize local distributed Ray scheduler
    
    # Instantiate 4 parallel inference workers (increase based on CPU cores/GPUs)
    worker_pool = [InferenceWorker.remote() for _ in range(4)]
    
    # Configure Streaming Consumer Config
    c = Consumer({
        'bootstrap.servers': 'localhost:19092',
        'group.id': 'analytics-pipeline-group',
        'auto.offset.reset': 'latest',
        'enable.auto.commit': True
    })
    c.subscribe(['video-frames'])

    print("Pipeline online. Listening for frames...")
    
    in_flight_tasks = {}
    worker_index = 0
    MAX_IN_FLIGHT_TASKS = 20 # CRITICAL: Manages system backpressure

    try:
       while True:
            # Handle system backpressure loop
            if len(in_flight_tasks) >= MAX_IN_FLIGHT_TASKS:
                # Wait for at least one worker task to free up its execution slot
                ready_ids, _ = ray.wait(list(in_flight_tasks.keys()), num_returns=1)
                for ready_id in ready_ids:
                    result = ray.get(ready_id)
                    print(result)
                    del in_flight_tasks[ready_id]

            msg = c.poll(timeout=0.01)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                else:
                    print(msg.error())
                    break

            # Parse payload
            payload = json.loads(msg.value().decode('utf-8'))

            # Dispatch to Ray worker
           # Round-robin allocation strategy to assign payload metadata to a Ray Actor
            worker = worker_pool[worker_index]
            worker_index = (worker_index + 1) % len(worker_pool)
            
            # Fire off asynchronous processing task execution non-blocking
            task_object_id = worker.process_frame.remote(payload)
            in_flight_tasks[task_object_id] = payload['frame_id']
    except KeyboardInterrupt:
        print("Shutting down data pipeline execution...")
    finally:
        c.close()
        ray.shutdown()

if __name__ == "__main__":
    run_pipeline()
