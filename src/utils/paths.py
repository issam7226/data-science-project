import os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Data paths
RAW_DATA = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DATA = os.path.join(PROJECT_ROOT, "data", "processed")

# Plot variable path
PLOT_VARIABLE = os.path.join(PROJECT_ROOT, "result", "plot_variable") 