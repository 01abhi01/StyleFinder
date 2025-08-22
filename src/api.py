from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict, List, Any, Optional
import uvicorn
import tempfile
import os
import logging
from datetime import datetime
import shutil

from .fashion_rag import FashionRAG
from .config import settings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Fashion Style Finder API",
    description="Multimodal RAG system for fashion analysis and recommendations",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global RAG instance
fashion_rag: Optional[FashionRAG] = None

# Pydantic models for API requests
class AnalyzeRequest(BaseModel):
    include_similar_search: bool = True
    include_llm_analysis: bool = True
    top_k: int = 5

class SearchRequest(BaseModel):
    top_k: int = 10
    filters: Optional[Dict[str, Any]] = None

class StyleAdviceRequest(BaseModel):
    query: str
    style_preferences: Optional[Dict[str, Any]] = None
    include_items: bool = True

class AddItemRequest(BaseModel):
    item_id: str
    metadata: Optional[Dict[str, Any]] = None

class TrendAnalysisRequest(BaseModel):
    filters: Optional[Dict[str, Any]] = None
    sample_size: int = 1000

# Initialize RAG system on startup
@app.on_event("startup")
async def startup_event():
    """Initialize the Fashion RAG system on startup."""
    global fashion_rag
    try:
        logger.info("Initializing Fashion RAG system...")
        fashion_rag = FashionRAG(
            vector_store_type="chroma",  # Can be configured via environment
            use_multimodal_encoder=True
        )
        logger.info("Fashion RAG system initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Fashion RAG system: {e}")
        # Don't raise here - let the app start but return errors for requests

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    global fashion_rag
    return {
        "status": "healthy" if fashion_rag else "unhealthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }

@app.post("/analyze")
async def analyze_image(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    include_similar_search: bool = Form(True),
    include_llm_analysis: bool = Form(True),
    top_k: int = Form(5)
):
    """
    Analyze a fashion image.
    
    Upload an image and get comprehensive fashion analysis including:
    - Attribute extraction (category, style, colors)
    - Similar item search
    - LLM-powered detailed analysis
    - Outfit recommendations
    """
    global fashion_rag
    
    if not fashion_rag:
        raise HTTPException(status_code=503, detail="Fashion RAG system not initialized")
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name
        
        # Analyze image
        result = fashion_rag.analyze_image(
            image_path=temp_path,
            include_similar_search=include_similar_search,
            include_llm_analysis=include_llm_analysis,
            top_k=top_k
        )
        
        # Schedule cleanup of temp file
        background_tasks.add_task(os.unlink, temp_path)
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error analyzing image: {e}")
        # Clean up temp file on error
        if 'temp_path' in locals():
            try:
                os.unlink(temp_path)
            except:
                pass
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.post("/search")
async def search_similar(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    top_k: int = Form(10),
    filters: str = Form(None)  # JSON string of filters
):
    """
    Search for similar fashion items.
    
    Upload an image to find similar items in the catalog.
    """
    global fashion_rag
    
    if not fashion_rag:
        raise HTTPException(status_code=503, detail="Fashion RAG system not initialized")
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Parse filters if provided
        filter_dict = None
        if filters:
            import json
            filter_dict = json.loads(filters)
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name
        
        # Search for similar items
        result = fashion_rag.search_similar_items(
            image_path=temp_path,
            top_k=top_k,
            filters=filter_dict
        )
        
        # Schedule cleanup of temp file
        background_tasks.add_task(os.unlink, temp_path)
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error searching similar items: {e}")
        # Clean up temp file on error
        if 'temp_path' in locals():
            try:
                os.unlink(temp_path)
            except:
                pass
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.post("/add-item")
async def add_fashion_item(
    background_tasks: BackgroundTasks,
    item_id: str = Form(...),
    file: UploadFile = File(...),
    metadata: str = Form(None)  # JSON string of metadata
):
    """
    Add a new fashion item to the catalog.
    
    Upload an image with item ID and optional metadata.
    """
    global fashion_rag
    
    if not fashion_rag:
        raise HTTPException(status_code=503, detail="Fashion RAG system not initialized")
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Parse metadata if provided
        metadata_dict = {}
        if metadata:
            import json
            metadata_dict = json.loads(metadata)
        
        # Save uploaded file permanently
        os.makedirs("./data/fashion_dataset", exist_ok=True)
        file_path = f"./data/fashion_dataset/{item_id}.jpg"
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Add item to catalog
        result = fashion_rag.add_fashion_item(
            item_id=item_id,
            image_path=file_path,
            metadata=metadata_dict
        )
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error adding fashion item: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to add item: {str(e)}")

@app.post("/add-items-batch")
async def add_fashion_items_batch(items_data: List[Dict[str, Any]]):
    """
    Add multiple fashion items to the catalog.
    
    Provide a list of items with id, image_path, and optional metadata.
    """
    global fashion_rag
    
    if not fashion_rag:
        raise HTTPException(status_code=503, detail="Fashion RAG system not initialized")
    
    try:
        result = fashion_rag.add_fashion_items_batch(items_data)
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error adding fashion items batch: {e}")
        raise HTTPException(status_code=500, detail=f"Batch add failed: {str(e)}")

@app.post("/style-advice")
async def get_style_advice(request: StyleAdviceRequest):
    """
    Get personalized style advice.
    
    Ask fashion questions and get expert advice based on your preferences
    and available catalog items.
    """
    global fashion_rag
    
    if not fashion_rag:
        raise HTTPException(status_code=503, detail="Fashion RAG system not initialized")
    
    try:
        result = fashion_rag.get_style_recommendations(
            user_query=request.query,
            style_preferences=request.style_preferences,
            include_items=request.include_items
        )
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error getting style advice: {e}")
        raise HTTPException(status_code=500, detail=f"Style advice failed: {str(e)}")

@app.post("/analyze-trends")
async def analyze_trends(request: TrendAnalysisRequest):
    """
    Analyze fashion trends in the catalog.
    
    Get insights about current trends, popular categories, and style directions
    based on the catalog items.
    """
    global fashion_rag
    
    if not fashion_rag:
        raise HTTPException(status_code=503, detail="Fashion RAG system not initialized")
    
    try:
        result = fashion_rag.analyze_collection_trends(
            filters=request.filters,
            sample_size=request.sample_size
        )
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error analyzing trends: {e}")
        raise HTTPException(status_code=500, detail=f"Trend analysis failed: {str(e)}")

@app.get("/collection-stats")
async def get_collection_stats():
    """
    Get statistics about the fashion catalog.
    
    Returns information about the number of items, categories, styles, etc.
    """
    global fashion_rag
    
    if not fashion_rag:
        raise HTTPException(status_code=503, detail="Fashion RAG system not initialized")
    
    try:
        stats = fashion_rag.get_collection_stats()
        return JSONResponse(content=stats)
        
    except Exception as e:
        logger.error(f"Error getting collection stats: {e}")
        raise HTTPException(status_code=500, detail=f"Stats retrieval failed: {str(e)}")

@app.post("/export-collection")
async def export_collection(export_path: str = Form("./data/export.json")):
    """
    Export the fashion catalog to a file.
    
    Export all catalog data for backup or analysis purposes.
    """
    global fashion_rag
    
    if not fashion_rag:
        raise HTTPException(status_code=503, detail="Fashion RAG system not initialized")
    
    try:
        result = fashion_rag.export_collection(export_path)
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Error exporting collection: {e}")
        raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"detail": "Endpoint not found"}
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

# Development server
if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug
    )
