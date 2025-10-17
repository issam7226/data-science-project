import os
from utils.paths import PROJECT_ROOT

# Root folder where all results are stored
results_dir = os.path.join(PROJECT_ROOT, "result")

deleted_files = []

for root, dirs, files in os.walk(results_dir):
    for file in files:
        # delete all monthly prediction files (pred_YYYY-MM.csv)
        if file.startswith("pred_") and file.endswith(".csv"):
            full_path = os.path.join(root, file)
            try:
                os.remove(full_path)
                deleted_files.append(full_path)
            except Exception as e:
                print(f"⚠️ Could not delete {full_path}: {e}")

if deleted_files:
    print(f"\n🧹 Deleted {len(deleted_files)} monthly prediction files:\n")
    for f in deleted_files:
        print(f" - {f}")
else:
    print("\n✅ No monthly 'pred_*.csv' files found — nothing deleted.")



import os
from utils.paths import PROJECT_ROOT

# Root folder where all results are stored
results_dir = os.path.join(PROJECT_ROOT, "result")

deleted_files = []

for root, dirs, files in os.walk(results_dir):
    for file in files:
        # Delete model files named like model_YYYY-MM.pkl
        if file.startswith("model_") and file.endswith(".pkl"):
            full_path = os.path.join(root, file)
            try:
                os.remove(full_path)
                deleted_files.append(full_path)
            except Exception as e:
                print(f"⚠️ Could not delete {full_path}: {e}")

if deleted_files:
    print(f"\n🧹 Deleted {len(deleted_files)} model .pkl files:\n")
    for f in deleted_files:
        print(f" - {f}")
else:
    print("\n✅ No model_*.pkl files found — nothing deleted.")

import os

# Root folder of your project
PROJECT_ROOT = "/Users/issamfakir/Documents/data-science-project"

deleted = []
for root, dirs, files in os.walk(PROJECT_ROOT):
    for file in files:
        if file.endswith(".json"):
            path = os.path.join(root, file)
            try:
                os.remove(path)
                deleted.append(path)
            except Exception as e:
                print(f"❌ Error deleting {path}: {e}")

print(f"\n✅ Deleted {len(deleted)} JSON files:")
for f in deleted:
    print(f"  - {f}")
