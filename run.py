"""Start the Streamlit MRI analysis application."""
import subprocess
import sys


if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", "app/main.py"]))
