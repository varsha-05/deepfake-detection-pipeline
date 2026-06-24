# Deepfake Detection Pipeline

An end-to-end, ultra-low-latency distributed pipeline designed to ingest live video streams and perform real-time deepfake detection. By leveraging a decoupled microservices architecture, the system guarantees high fault tolerance and parallelized AI inference without frame drops.

## 🚀 Key Features
* **Asynchronous AI Inference:** Utilizes a **Ray Actor Pool** for round-robin frame distribution across parallel processing workers.
* **Resilient Message Ingestion:** Uses **Redpanda (Kafka)** to buffer incoming video frame payloads, preventing data loss during traffic spikes or pipeline downtime.
* **Sub-Millisecond State Storage:** Integrates **Redis** as a high-speed sink for real-time latency monitoring and classification records.
* **Deep Learning Engine:** Features a localized **PyTorch implementation (MesoNetLight)** optimized for rapid frame-by-frame binary classification.
* **Containerized Infrastructure:** Entire backend architecture (Redpanda, Redis) is managed seamlessly via **Docker Compose**.
