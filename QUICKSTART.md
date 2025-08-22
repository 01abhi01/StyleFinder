# Fashion Style Finder - Quick Start Guide

This guide will help you get started with the Fashion Style Finder system quickly.

## Prerequisites

- Python 3.8 or higher
- Git
- Claude API key from Anthropic

## Installation

1. **Clone and navigate to the project:**
```bash
git clone <your-repo-url>
cd StyleFinder
```

2. **Create virtual environment:**
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables:**
```bash
# Copy the example file
copy .env.example .env

# Edit .env and add your Claude API key:
ANTHROPIC_API_KEY=your_claude_api_key_here
```

## Quick Test

1. **Create sample data:**
```bash
python create_sample_data.py
```

2. **Start the API server:**
```bash
uvicorn src.api:app --reload --port 8000
```

3. **Launch the web interface (in a new terminal):**
```bash
streamlit run app.py
```

4. **Access the application:**
   - Web Interface: http://localhost:8501
   - API Documentation: http://localhost:8000/docs

## Basic Usage

### Web Interface

1. **Analyze Fashion Items:**
   - Go to "Analyze Fashion Item"
   - Upload a fashion image
   - Get AI analysis, similar items, and styling advice

2. **Search Similar Items:**
   - Upload an image to find similar items in the catalog

3. **Add Items to Catalog:**
   - Upload fashion images with metadata
   - Build your fashion database

4. **Get Style Advice:**
   - Ask fashion questions
   - Get personalized recommendations

### Python API

```python
from src.fashion_rag import FashionRAG

# Initialize the system
rag = FashionRAG()

# Analyze an image
result = rag.analyze_image("path/to/image.jpg")
print(result)

# Add items to catalog
rag.add_fashion_item(
    item_id="my_item_1",
    image_path="path/to/image.jpg",
    metadata={"category": "dress", "brand": "Designer"}
)

# Search similar items
similar = rag.search_similar_items("query_image.jpg")
```

### REST API

```bash
# Analyze an image
curl -X POST "http://localhost:8000/analyze" \
  -F "file=@image.jpg" \
  -F "include_llm_analysis=true"

# Add an item
curl -X POST "http://localhost:8000/add-item" \
  -F "file=@image.jpg" \
  -F "item_id=test_item" \
  -F "metadata={\"category\": \"dress\"}"
```

## System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Image Input   │────│ Vision Models   │────│ Vector Database │
└─────────────────┘    │ (CLIP + Custom) │    │ (ChromaDB)      │
                       └─────────────────┘    └─────────────────┘
                              │                        │
                              ▼                        ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Fashion Dataset │────│ Similarity      │────│ Retrieved Items │
└─────────────────┘    │ Search          │    └─────────────────┘
                       └─────────────────┘            │
                                                      ▼
                                              ┌─────────────────┐
                                              │ Claude LLM      │
                                              │ Analysis        │
                                              └─────────────────┘
```

## Key Features

- **🔍 Fashion Analysis:** Extract categories, styles, colors from images
- **🎯 Similarity Search:** Find visually similar fashion items
- **🤖 AI Insights:** Detailed fashion analysis using Claude
- **👔 Style Advice:** Personalized fashion recommendations
- **📊 Trend Analysis:** Analyze fashion trends in your catalog
- **🌐 Web Interface:** Easy-to-use Streamlit application
- **🔌 REST API:** Programmatic access to all features

## Troubleshooting

### Common Issues

1. **API not starting:**
   - Check if port 8000 is available
   - Verify all dependencies are installed
   - Check Python version (3.8+ required)

2. **Claude API errors:**
   - Verify your API key is correct
   - Check your API usage limits
   - Ensure you have the latest anthropic library

3. **Memory issues:**
   - Reduce batch sizes
   - Use smaller images
   - Consider using FAISS instead of ChromaDB for large datasets

4. **Model loading errors:**
   - Ensure internet connection for downloading models
   - Check disk space for model storage
   - Verify transformers library version

### Performance Tips

1. **Image optimization:**
   - Resize images to 224x224 or 512x512
   - Use JPEG format for smaller file sizes

2. **Vector store optimization:**
   - Use FAISS for very large datasets (>10k items)
   - Regularly backup your vector database

3. **Memory management:**
   - Process images in batches
   - Clear cache periodically

## Next Steps

1. **Customize for your needs:**
   - Modify fashion categories in `src/config.py`
   - Train custom fashion models
   - Add new analysis features

2. **Scale the system:**
   - Deploy on cloud platforms
   - Use GPU acceleration
   - Implement caching strategies

3. **Integrate with other systems:**
   - Connect to e-commerce platforms
   - Add user management
   - Implement recommendation systems

## Support

- Check the documentation in `README.md`
- Run tests: `python tests/test_fashion_rag.py`
- Review example notebooks in `notebooks/`
- Check API documentation at http://localhost:8000/docs

For issues and questions, please check the project repository or create an issue.
