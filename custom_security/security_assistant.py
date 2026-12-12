
import pandas as pd

from log_analyzer import analyze_logs
from rag_engine import index_knowledge, search_knowledge, generate_answer


def run_security_assistant():
    print("\n=== AI Cybersecurity Assistant ===")

    # Step 1: Load security logs
    logs = pd.read_csv("sample_logs.csv")
    print(f"\nTotal logs analyzed: {len(logs)}")

    # Step 2: Detect suspicious IP addresses
    detections = analyze_logs(logs)

    if detections.empty:
        print("\nNo suspicious login patterns detected.")
        return

    # Step 3: Ensure the knowledge base is indexed
    index_knowledge()

    # Step 4: Investigate each detection with RAG + AI
    for _, detection in detections.iterrows():
        ip = detection["source_ip"]
        attempts = int(detection["failed_attempts"])
        severity = detection["severity"]

        question = (
            f"An IP address {ip} has {attempts} failed login attempts. "
            "What should an analyst investigate next?"
        )

        knowledge = search_knowledge(question)
        answer = generate_answer(question, knowledge)

        print("\n" + "=" * 50)
        print("SECURITY DETECTION")
        print(f"Source IP: {ip}")
        print(f"Failed attempts: {attempts}")
        print(f"Severity: {severity}")
        print("\nAI INVESTIGATION GUIDANCE:")
        print(answer)
        print("=" * 50)


if __name__ == "__main__":
    run_security_assistant()
