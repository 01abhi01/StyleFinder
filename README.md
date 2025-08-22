# Fashion Style Finder - Multimodal RAG System

A comprehensive multimodal RAG (Retrieval-Augmented Generation) system for fashion analysis that combines computer vision, vector similarity search, and LLM capabilities to perform detailed catalog-style fashion analysis from images.

## Features

- **Computer Vision**: Extract visual features from fashion images using CLIP and specialized fashion models
- **Vector Similarity Search**: Find similar fashion items using ChromaDB and FAISS
- **LLM Analysis**: Detailed fashion analysis using Claude API
- **Multimodal RAG**: Combine visual and textual information for comprehensive fashion insights
- **Style Catalog**: Build and query a fashion knowledge base
- **Web Interface**: Interactive Streamlit app for easy usage

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Image Input   │────│ Vision Encoder  │────│ Vector Database │
└─────────────────┘    └─────────────────┘    └─────────────────┘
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

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd StyleFinder
```

2. Create a virtual environment:
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Unix/macOS:
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys
```

## Configuration

Create a `.env` file with your API keys:
```
ANTHROPIC_API_KEY=your_claude_api_key_here
HUGGINGFACE_TOKEN=your_hf_token_here  # Optional
```

## Usage

### Quick Start

```python
from src.fashion_rag import FashionRAG

# Initialize the system
rag = FashionRAG()

# Analyze a fashion image
result = rag.analyze_image("path/to/fashion/image.jpg")
print(result)
```

### Web Interface

Launch the Streamlit app:
```bash
streamlit run app.py
```

### API Server

Start the FastAPI server:
```bash
uvicorn src.api:app --reload --port 8000
```

## Project Structure

```
StyleFinder/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration settings
│   ├── vision/
│   │   ├── __init__.py
│   │   ├── encoders.py        # Image feature extractors
│   │   └── fashion_models.py  # Fashion-specific models
│   ├── vector_store/
│   │   ├── __init__.py
│   │   ├── chroma_store.py    # ChromaDB implementation
│   │   └── faiss_store.py     # FAISS implementation
│   ├── llm/
│   │   ├── __init__.py
│   │   └── claude_client.py   # Claude API client
│   ├── fashion_rag.py         # Main RAG system
│   └── api.py                 # FastAPI endpoints
├── data/
│   ├── fashion_dataset/       # Fashion images and metadata
│   └── processed/             # Processed embeddings
├── models/                    # Saved model weights
├── notebooks/                 # Jupyter notebooks for experimentation
├── tests/                     # Unit tests
├── app.py                     # Streamlit web app
├── requirements.txt
├── .env.example
└── README.md
```

## API Endpoints

- `POST /analyze` - Analyze a fashion image
- `POST /search` - Search for similar items
- `GET /health` - Health check
- `POST /add-item` - Add new fashion item to database

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License
