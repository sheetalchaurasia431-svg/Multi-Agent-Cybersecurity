
import pandas as pd


def analyze_logs(df):
    """
    Detect repeated failed login attempts
    from the same IP address.
    """

    required_columns = {"source_ip", "event_type"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "CSV must contain source_ip and event_type columns."
        )

    failed_logins = df[
        df["event_type"].str.lower() == "failed_login"
    ]

    suspicious_ips = (
        failed_logins.groupby("source_ip")
        .size()
        .reset_index(name="failed_attempts")
    )

    suspicious_ips = suspicious_ips[
        suspicious_ips["failed_attempts"] >= 5
    ]

    return suspicious_ips


if __name__ == "__main__":
    logs = pd.read_csv("sample_logs.csv")
    results = analyze_logs(logs)

    print("\nSuspicious IP addresses:")
    print(results.to_string(index=False))
