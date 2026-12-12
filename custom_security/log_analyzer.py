

import pandas as pd


def analyze_logs(df):
    required_columns = {"source_ip", "event_type"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "CSV must contain source_ip and event_type columns."
        )

    df["event_type"] = df["event_type"].str.lower()

    failed_logins = df[
        df["event_type"] == "failed_login"
    ]

    suspicious_ips = (
        failed_logins.groupby("source_ip")
        .size()
        .reset_index(name="failed_attempts")
    )

    suspicious_ips = suspicious_ips[
        suspicious_ips["failed_attempts"] >= 5
    ].copy()

    suspicious_ips["severity"] = suspicious_ips[
        "failed_attempts"
    ].apply(
        lambda count: "HIGH" if count >= 10 else "MEDIUM"
    )

    return suspicious_ips


if __name__ == "__main__":
    logs = pd.read_csv("sample_logs.csv")
    results = analyze_logs(logs)

    print("\nCybersecurity Detection Results")
    print("=" * 40)

    if results.empty:
        print("No suspicious login patterns detected.")
    else:
        print(results.to_string(index=False))
