"""
Initialization script for the Intelligent Document Understanding System

This script sets up the project environment, downloads required models,
and prepares the system for document processing.
"""

import os
import subprocess
import sys
import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def install_requirements():
    """
    Install required Python packages from requirements.txt
    """
    logger.info("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        logger.info("Required packages installed successfully")
    except subprocess.CalledProcessError as e:
        logger.error(f"Error installing packages: {e}")
        return False
    return True

def download_spacy_model():
    """
    Download the spaCy English model
    """
    logger.info("Downloading spaCy English model...")
    try:
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        logger.info("spaCy English model downloaded successfully")
    except subprocess.CalledProcessError as e:
        logger.error(f"Error downloading spaCy model: {e}")
        return False
    return True

def create_directories():
    """
    Create necessary directories for the project
    """
    directories = [
        "uploads",
        "results",
        "models",
        "data/sample_documents"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")

def download_sample_documents():
    """
    Download sample documents for testing
    """
    logger.info("Setting up sample documents...")
    # In a real implementation, you would download actual sample documents
    # For now, we'll just create placeholder files
    sample_dir = Path("data/sample_documents")
    
    # Create placeholder files
    placeholders = {
        "sample_invoice.pdf": "This is a placeholder for an invoice document.",
        "sample_resume.pdf": "This is a placeholder for a resume document.",
        "sample_report.pdf": "This is a placeholder for a report document."
    }
    
    for filename, content in placeholders.items():
        filepath = sample_dir / filename
        with open(filepath, "w") as f:
            f.write(content)
        logger.info(f"Created sample document: {filename}")

def setup_environment():
    """
    Set up the complete environment for the document understanding system
    """
    logger.info("Setting up Intelligent Document Understanding System environment...")
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        logger.error("Failed to install requirements. Please check your internet connection and try again.")
        return False
    
    # Download spaCy model
    if not download_spacy_model():
        logger.warning("Failed to download spaCy model. You may need to install it manually.")
    
    # Download sample documents
    download_sample_documents()
    
    logger.info("Environment setup completed successfully!")
    logger.info("You can now run the API server with: python -m api.main")
    return True

def main():
    """
    Main function to run the initialization
    """
    print("Intelligent Document Understanding System - Environment Setup")
    print("=" * 60)
    
    success = setup_environment()
    
    if success:
        print("\nSetup completed successfully!")
        print("\nNext steps:")
        print("1. Run the API server: python -m api.main")
        print("2. Access the API documentation at: http://localhost:8000/docs")
        print("3. Upload documents using the /upload endpoint")
        print("4. Process documents using the /process/{document_id} endpoint")
    else:
        print("\nSetup failed. Please check the error messages above.")
        sys.exit(1)

if __name__ == "__main__":
    main()