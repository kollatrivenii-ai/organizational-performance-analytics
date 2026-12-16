"""
Organizational Performance Analytics
Requirements: pip install pandas numpy matplotlib
Run:          python performance_analytics.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_FILE = "employee_data.csv"
DEPARTMENTS = ["HR", "IT", "Sales", "Finance", "Marketing"]


def create_sample_data(n=100):
    """Create sample employee data (used only if no CSV file exists)."""
    rng = np.random.default_rng(42)
    assigned = rng.integers(20, 51, n)
    df = pd.DataFrame({
        "Employee_ID": [f"E{i:03d}" for i in range(1, n + 1)],
        "Department": rng.choice(DEPARTMENTS, n),
        "Tasks_Assigned": assigned,
        "Tasks_Completed": (assigned * rng.uniform(0.5, 1.0, n)).astype(int),
        "Quality_Score": rng.integers(55, 101, n),
        "Attendance_Percent": rng.integers(70, 101, n),
        "Training_Hours": rng.integers(0, 41, n),
    })
    df.to_csv(DATA_FILE, index=False)
    print(f"Sample data created: {DATA_FILE}")


def load_data():
    if not os.path.exists(DATA_FILE):
        create_sample_data()
    df = pd.read_csv(DATA_FILE).drop_duplicates().dropna()
    return df[df["Tasks_Assigned"] > 0].copy()


def calculate_performance(df):
    """Score = 40% productivity + 35% quality + 25% attendance."""
    df["Productivity"] = df["Tasks_Completed"] / df["Tasks_Assigned"] * 100
    df["Performance_Score"] = (
        0.40 * df["Productivity"]
        + 0.35 * df["Quality_Score"]
        + 0.25 * df["Attendance_Percent"]
    ).round(2)
    df["Rating"] = pd.cut(
        df["Performance_Score"],
        bins=[0, 65, 75, 85, float("inf")],
        labels=["Needs Improvement", "Average", "Good", "Excellent"],
        right=False,
    )
    return df


def department_summary(df):
    return (
        df.groupby("Department")
        .agg(
            Employees=("Employee_ID", "count"),
            Productivity=("Productivity", "mean"),
            Quality=("Quality_Score", "mean"),
            Attendance=("Attendance_Percent", "mean"),
            Performance=("Performance_Score", "mean"),
        )
        .round(2)
        .sort_values("Performance", ascending=False)
    )


def show_report(df, summary):
    columns = ["Employee_ID", "Department", "Performance_Score", "Rating"]
    print("\n===== ORGANIZATIONAL PERFORMANCE REPORT =====")
    print(f"Total Employees     : {len(df)}")
    print(f"Average Performance : {df['Performance_Score'].mean():.2f}")
    print(f"Best Department     : {summary.index[0]}")
    print("\n--- Department Summary ---")
    print(summary.to_string())
    print("\n--- Top 5 Performers ---")
    print(df.nlargest(5, "Performance_Score")[columns].to_string(index=False))
    print("\n--- Bottom 5 Performers ---")
    print(df.nsmallest(5, "Performance_Score")[columns].to_string(index=False))


def create_dashboard(df, summary):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Organizational Performance Dashboard", fontsize=16)

    axes[0, 0].bar(summary.index, summary["Performance"])
    axes[0, 0].set_title("Average Performance by Department")
    axes[0, 0].set_ylim(0, 100)

    counts = df["Rating"].value_counts(sort=False)
    counts = counts[counts > 0]
    axes[0, 1].pie(counts, labels=counts.index, autopct="%1.1f%%")
    axes[0, 1].set_title("Rating Distribution")

    axes[1, 0].hist(df["Performance_Score"], bins=10, edgecolor="black")
    axes[1, 0].set_title("Performance Score Spread")
    axes[1, 0].set_xlabel("Score")
    axes[1, 0].set_ylabel("Employees")

    axes[1, 1].scatter(df["Training_Hours"], df["Performance_Score"])
    axes[1, 1].set_title("Training Hours vs Performance")
    axes[1, 1].set_xlabel("Training Hours")
    axes[1, 1].set_ylabel("Score")

    plt.tight_layout()
    plt.savefig("dashboard.png", dpi=150)
    plt.show()


def main():
    df = calculate_performance(load_data())
    summary = department_summary(df)
    show_report(df, summary)
    df.to_csv("performance_report.csv", index=False)
    summary.to_csv("department_summary.csv")
    create_dashboard(df, summary)
    print("\nFiles saved: performance_report.csv, department_summary.csv, dashboard.png")


if __name__ == "__main__":
    main()
