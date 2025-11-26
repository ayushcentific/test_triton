import time
import requests

TRITON_METRICS_URL = "http://localhost:7000/metrics"

def fetch_metrics():
    try:
        resp = requests.get(TRITON_METRICS_URL, timeout=2)
        resp.raise_for_status()
        return resp.text
    except Exception as e:
        print(f"[ERROR] Failed to fetch metrics: {e}")
        return None


def parse_interesting_metrics(metrics_text):
    """
    Extract only the most important Triton metrics related to performance.
    Modify or extend based on your needs.
    """
    interesting_keys = [
        "nv_gpu_utilization",
        "nv_gpu_memory_used_bytes",
        "nv_inference_count",
        "nv_inference_exec_count",
        "nv_inference_request_success",
        "nv_inference_queue_duration_us",
        "nv_inference_compute_input_duration_us",
        "nv_inference_compute_infer_duration_us",
        "nv_inference_compute_output_duration_us",
        "nv_inference_request_duration_us",
        "nv_inference_request_batch_size_bucket"
    ]

    filtered_lines = [
        line for line in metrics_text.splitlines()
        if any(key in line for key in interesting_keys)
    ]
    return "\n".join(filtered_lines)


def monitor(interval=2):
    print("🔄 Monitoring Triton metrics every", interval, "seconds...\n")
    while True:
        metrics = fetch_metrics()
        if metrics:
            print("=============================================")
            print(parse_interesting_metrics(metrics))
            print("=============================================\n")
        time.sleep(interval)


if __name__ == "__main__":
    monitor(interval=2)
