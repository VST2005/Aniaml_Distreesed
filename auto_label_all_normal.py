import os
import csv

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(PROJECT_ROOT, "data", "labels.csv")


def main():
    if not os.path.isfile(CSV_PATH):
        raise RuntimeError(f"CSV file not found: {CSV_PATH}")

    rows = []
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if "filename" not in fieldnames or "label" not in fieldnames:
            raise RuntimeError(f"CSV must have columns: filename,label. Found: {fieldnames}")
        for row in reader:
            if not row["label"].strip():
                row["label"] = "normal"   # auto-fill
            rows.append(row)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ Updated {CSV_PATH}: all empty labels set to 'normal'.")


if __name__ == "__main__":
    main()
