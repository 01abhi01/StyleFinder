#!/usr/bin/env python3
"""
Fashion Style Finder - Setup Script

Automated setup script for the Fashion RAG system.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

def run_command(command, description, check=True):
    """Run a shell command with description."""
    print(f"🔧 {description}...")
    try:
        if isinstance(command, str):
            result = subprocess.run(command, shell=True, check=check, capture_output=True, text=True)
        else:
            result = subprocess.run(command, check=check, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"✅ {description} completed successfully")
            return True
        else:
            print(f"❌ {description} failed: {result.stderr}")
            return False
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        return False
    except Exception as e:
        print(f"❌ {description} failed with exception: {e}")
        return False

def check_python_version():
    """Check if Python version is adequate."""
    version = sys.version_info
    if version < (3, 8):
        print(f"❌ Python {version.major}.{version.minor} is too old. Please install Python 3.8 or newer.")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is suitable")
    return True

def create_virtual_environment():
    """Create virtual environment if it doesn't exist."""
    if not os.path.exists("venv"):
        return run_command([sys.executable, "-m", "venv", "venv"], "Creating virtual environment")
    else:
        print("✅ Virtual environment already exists")
        return True

def install_requirements():
    """Install requirements in virtual environment."""
    if os.name == 'nt':  # Windows
        pip_path = "venv\\Scripts\\pip"
        python_path = "venv\\Scripts\\python"
    else:  # Unix/Linux/macOS
        pip_path = "venv/bin/pip"
        python_path = "venv/bin/python"
    
    # Upgrade pip first
    run_command([python_path, "-m", "pip", "install", "--upgrade", "pip"], 
               "Upgrading pip", check=False)
    
    # Install requirements
    return run_command([pip_path, "install", "-r", "requirements.txt"], 
                      "Installing requirements")

def create_directories():
    """Create necessary directories."""
    directories = [
        "data",
        "data/fashion_dataset",
        "data/processed",
        "data/chroma_db",
        "models",
        "notebooks"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✅ Created necessary directories")
    return True

def setup_environment_file():
    """Setup .env file if it doesn't exist."""
    if not os.path.exists(".env"):
        if os.path.exists(".env.example"):
            shutil.copy(".env.example", ".env")
            print("✅ Created .env file from .env.example")
            print("⚠️  Please edit .env and add your API keys!")
            return True
        else:
            # Create basic .env file
            with open(".env", "w") as f:
                f.write("# Fashion Style Finder Environment Variables\\n")
                f.write("ANTHROPIC_API_KEY=your_claude_api_key_here\\n")
                f.write("HUGGINGFACE_TOKEN=your_hf_token_here\\n")
                f.write("\\n# Database settings\\n")
                f.write("CHROMA_PERSIST_DIRECTORY=./data/chroma_db\\n")
                f.write("FAISS_INDEX_PATH=./data/faiss_index\\n")
            print("✅ Created basic .env file")
            print("⚠️  Please edit .env and add your API keys!")
            return True
    else:
        print("✅ .env file already exists")
        return True

def test_installation():
    """Test the installation."""
    if os.name == 'nt':  # Windows
        python_path = "venv\\Scripts\\python"
    else:  # Unix/Linux/macOS
        python_path = "venv/bin/python"
    
    test_command = [python_path, "-c", """
import sys
sys.path.append('src')
try:
    from src.fashion_rag import FashionRAG
    print('✅ Fashion RAG import successful')
except Exception as e:
    print(f'❌ Fashion RAG import failed: {e}')
    sys.exit(1)
"""]
    
    return run_command(test_command, "Testing installation")

def main():
    """Main setup function."""
    print("👗 Fashion Style Finder - Setup")
    print("=" * 50)
    print("Setting up the multimodal RAG system for fashion analysis...")
    print()
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Create virtual environment
    if not create_virtual_environment():
        return False
    
    # Install requirements
    if not install_requirements():
        print("❌ Failed to install requirements. Please check your internet connection and try again.")
        return False
    
    # Create directories
    if not create_directories():
        return False
    
    # Setup environment file
    if not setup_environment_file():
        return False
    
    # Test installation
    if not test_installation():
        print("❌ Installation test failed. Please check the error messages above.")
        return False
    
    print()
    print("🎉 Setup completed successfully!")
    print()
    print("Next steps:")
    print("1. Edit .env file and add your Claude API key:")
    print("   ANTHROPIC_API_KEY=your_actual_api_key_here")
    print()
    print("2. Create sample data:")
    if os.name == 'nt':
        print("   venv\\Scripts\\python create_sample_data.py")
    else:
        print("   venv/bin/python create_sample_data.py")
    print()
    print("3. Start the API server:")
    if os.name == 'nt':
        print("   venv\\Scripts\\python -m uvicorn src.api:app --reload --port 8000")
    else:
        print("   venv/bin/python -m uvicorn src.api:app --reload --port 8000")
    print()
    print("4. Launch the web interface (in another terminal):")
    if os.name == 'nt':
        print("   venv\\Scripts\\python -m streamlit run app.py")
    else:
        print("   venv/bin/python -m streamlit run app.py")
    print()
    print("5. Run the demo:")
    if os.name == 'nt':
        print("   venv\\Scripts\\python demo.py")
    else:
        print("   venv/bin/python demo.py")
    print()
    print("For more information, see QUICKSTART.md")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
