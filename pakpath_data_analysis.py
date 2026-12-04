"""
PakPath Data Analysis - practice project
Topics covered (jo aap parh chuke hain):
  1. Exception Handling
  2. Object-Oriented Programming (class)
  3. NumPy Core Operations
  4. Pandas DataFrames
  5. Data Cleaning & Transformation
  6. Handling Missing Values
  7. Merging & GroupBy
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------
# 1) Class-based project + Exception Handling
# ---------------------------------------------------------------
class SurveyAnalyzer:
    """Student survey data ko clean aur analyze karne wali class."""

    def __init__(self, students, careers):
        self.students = students.copy()
        self.careers = careers.copy()

    # ---- Data Cleaning & Transformation ----
    def clean(self):
        df = self.students

        # Text columns: extra spaces hatao, Title Case karo
        df["city"] = df["city"].str.strip().str.title()
        df["favorite_subject"] = df["favorite_subject"].str.strip().str.title()

        # Duplicate rows hatao
        before = len(df)
        df = df.drop_duplicates()
        print(f"Duplicates removed: {before - len(df)}")

        # Marks ko number banao (galat text ho to NaN ban jaye)
        df["math_marks"] = pd.to_numeric(df["math_marks"], errors="coerce")

        # ---- Handling Missing Values ----
        print("\nMissing values before:\n", df.isna().sum())
        df["math_marks"] = df["math_marks"].fillna(df["math_marks"].median())
        df["city"] = df["city"].fillna("Unknown")
        df = df.dropna(subset=["favorite_subject"])  # subject ke baghair row useless
        print("\nMissing values after:\n", df.isna().sum())

        # ---- Transformation: nayi column banao ----
        df["level"] = pd.cut(
            df["math_marks"],
            bins=[0, 50, 75, 100],
            labels=["Beginner", "Intermediate", "Advanced"],
        )
        self.students = df.reset_index(drop=True)
        return self

    # ---- Merging ----
    def merge_careers(self):
        self.merged = self.students.merge(
            self.careers, on="favorite_subject", how="left"
        )
        self.merged["suggested_career"] = self.merged["suggested_career"].fillna(
            "Explore more"
        )
        return self.merged

    # ---- GroupBy ----
    def summary_by_city(self):
        return (
            self.students.groupby("city")["math_marks"]
            .agg(["count", "mean", "max"])
            .round(1)
            .sort_values("mean", ascending=False)
        )

    def career_counts(self):
        return self.merged.groupby("suggested_career").size().sort_values(ascending=False)


# ---------------------------------------------------------------
# 2) Safe file loading with try / except
# ---------------------------------------------------------------
def load_csv(path, fallback):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        print(f"'{path}' nahi mili, sample data use ho raha hai.")
        return fallback
    except pd.errors.EmptyDataError:
        print("File khali hai, sample data use ho raha hai.")
        return fallback


# ---------------------------------------------------------------
# 3) Sample data (messy on purpose, taake cleaning practice ho)
# ---------------------------------------------------------------
students_raw = pd.DataFrame(
    {
        "student_id": [1, 2, 3, 4, 5, 6, 7, 7],
        "city": ["karachi ", "Lahore", " islamabad", None, "karachi", "Quetta", "lahore", "lahore"],
        "favorite_subject": ["math", "Biology ", "computer science", "art", "Math", None, "geography", "geography"],
        "math_marks": [88, "72", None, 45, 91, "abc", 60, 60],
    }
)

careers = pd.DataFrame(
    {
        "favorite_subject": ["Math", "Biology", "Computer Science", "Art", "Geography"],
        "suggested_career": [
            "Data Analyst",
            "Doctor",
            "Software Developer",
            "Designer",
            "Environmental Scientist",
        ],
    }
)

# ---------------------------------------------------------------
# 4) NumPy Core Operations
# ---------------------------------------------------------------
def numpy_demo(marks):
    arr = np.array(marks, dtype=float)
    arr = arr[~np.isnan(arr)]  # NaN nikal do
    print("\n--- NumPy ---")
    print("Mean   :", np.mean(arr).round(2))
    print("Median :", np.median(arr))
    print("Std dev:", np.std(arr).round(2))
    print("Above 70:", arr[arr > 70])          # boolean indexing
    print("Normalized (0-1):", ((arr - arr.min()) / (arr.max() - arr.min())).round(2))


# ---------------------------------------------------------------
# 5) Run everything
# ---------------------------------------------------------------
if __name__ == "__main__":
    data = load_csv("students.csv", students_raw)

    try:
        analyzer = SurveyAnalyzer(data, careers).clean()
        merged = analyzer.merge_careers()

        print("\n--- Cleaned + Merged Data ---")
        print(merged)

        print("\n--- Average marks by city ---")
        print(analyzer.summary_by_city())

        print("\n--- Career suggestions count ---")
        print(analyzer.career_counts())

        numpy_demo(analyzer.students["math_marks"].to_numpy())

    except KeyError as e:
        print(f"Column nahi mili: {e}")
    except Exception as e:
        print(f"Kuch ghalat hua: {e}")
