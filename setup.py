"""
setup.py
--------
Run this ONCE before running main.py.
It installs all required packages and downloads NLTK data.

Usage:
    python setup.py
"""

import subprocess
import sys
import os


def install_packages():
    """Install all required packages from requirements.txt."""
    req_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")

    print("=" * 55)
    print("  Installing required packages...")
    print("=" * 55)

    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", req_file
        ])
        print("\n  All packages installed successfully.")
    except subprocess.CalledProcessError as e:
        print(f"\n  ERROR: Package installation failed.\n  {e}")
        sys.exit(1)


def download_nltk_data():
    """Download required NLTK datasets."""
    print("\n" + "=" * 55)
    print("  Downloading NLTK data...")
    print("=" * 55)

    import nltk
    resources = ["punkt", "punkt_tab", "stopwords"]
    for resource in resources:
        print(f"  Downloading: {resource}")
        nltk.download(resource, quiet=False)

    print("\n  NLTK data downloaded successfully.")


if __name__ == "__main__":
    install_packages()
    download_nltk_data()

    print("\n" + "=" * 55)
    print("  Setup complete!")
    print("  Now run:  python main.py")
    print("=" * 55)
