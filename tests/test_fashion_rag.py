import unittest
import tempfile
import os
import shutil
from PIL import Image
import numpy as np

import sys
sys.path.append('../src')

from src.fashion_rag import FashionRAG
from src.vision.encoders import CLIPEncoder, FashionAttributeExtractor
from src.vector_store.chroma_store import ChromaFashionStore
from src.llm.claude_client import ClaudeFashionAnalyst

class TestFashionRAG(unittest.TestCase):
    """Test suite for Fashion RAG system."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_image_path = os.path.join(self.temp_dir, "test_image.jpg")
        
        # Create a simple test image
        test_image = Image.new('RGB', (224, 224), color='red')
        test_image.save(self.test_image_path)
        
        # Initialize RAG system with test directory
        self.rag = FashionRAG(vector_store_type="chroma")
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_clip_encoder(self):
        """Test CLIP encoder functionality."""
        encoder = CLIPEncoder()
        
        # Test image encoding
        embedding = encoder.encode_image(self.test_image_path)
        self.assertIsInstance(embedding, np.ndarray)
        self.assertEqual(len(embedding.shape), 1)
        
        # Test text encoding
        text_embedding = encoder.encode_text("red dress")
        self.assertIsInstance(text_embedding, np.ndarray)
    
    def test_attribute_extractor(self):
        """Test fashion attribute extraction."""
        extractor = FashionAttributeExtractor()
        
        attributes = extractor.extract_all_attributes(self.test_image_path)
        
        self.assertIn("category", attributes)
        self.assertIn("style", attributes)
        self.assertIn("colors", attributes)
        
        # Check structure
        self.assertIn("category", attributes["category"])
        self.assertIn("confidence", attributes["category"])
    
    def test_add_item(self):
        """Test adding a fashion item."""
        result = self.rag.add_fashion_item(
            item_id="test_item_1",
            image_path=self.test_image_path,
            metadata={"brand": "TestBrand", "price": 50.0}
        )
        
        self.assertTrue(result["success"])
        self.assertEqual(result["item_id"], "test_item_1")
        self.assertIn("attributes", result)
    
    def test_search_similar(self):
        """Test similarity search."""
        # First add an item
        self.rag.add_fashion_item(
            item_id="test_item_1",
            image_path=self.test_image_path,
            metadata={"category": "tops"}
        )
        
        # Search for similar items
        result = self.rag.search_similar_items(
            image_path=self.test_image_path,
            top_k=5
        )
        
        self.assertTrue(result["success"])
        self.assertIn("similar_items", result)
    
    def test_analyze_image(self):
        """Test complete image analysis."""
        result = self.rag.analyze_image(
            image_path=self.test_image_path,
            include_similar_search=False,
            include_llm_analysis=False
        )
        
        self.assertTrue(result["success"])
        self.assertIn("attributes", result)
        self.assertEqual(result["image_path"], self.test_image_path)
    
    def test_batch_add_items(self):
        """Test batch adding items."""
        # Create another test image
        test_image_2_path = os.path.join(self.temp_dir, "test_image_2.jpg")
        test_image_2 = Image.new('RGB', (224, 224), color='blue')
        test_image_2.save(test_image_2_path)
        
        items = [
            {
                "id": "batch_item_1",
                "image_path": self.test_image_path,
                "metadata": {"category": "tops", "color": "red"}
            },
            {
                "id": "batch_item_2", 
                "image_path": test_image_2_path,
                "metadata": {"category": "bottoms", "color": "blue"}
            }
        ]
        
        result = self.rag.add_fashion_items_batch(items)
        
        self.assertTrue(result["success"])
        self.assertEqual(result["successful_items"], 2)
        self.assertEqual(result["failed_items"], 0)

class TestVectorStore(unittest.TestCase):
    """Test vector store functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.store = ChromaFashionStore(
            persist_directory=os.path.join(self.temp_dir, "test_chroma")
        )
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_add_and_search(self):
        """Test adding items and searching."""
        # Add test item
        embedding = np.random.rand(512).astype(np.float32)
        metadata = {"category": "dress", "style": "casual", "color": "red"}
        
        self.store.add_item("test_item", embedding, metadata)
        
        # Search
        results = self.store.search_similar(embedding, top_k=5)
        
        self.assertEqual(len(results["ids"]), 1)
        self.assertEqual(results["ids"][0], "test_item")
    
    def test_filters(self):
        """Test metadata filtering."""
        # Add multiple items
        for i in range(3):
            embedding = np.random.rand(512).astype(np.float32)
            metadata = {
                "category": "tops" if i < 2 else "bottoms",
                "style": "casual",
                "color": f"color_{i}"
            }
            self.store.add_item(f"item_{i}", embedding, metadata)
        
        # Search with filter
        query_embedding = np.random.rand(512).astype(np.float32)
        results = self.store.search_similar(
            query_embedding, 
            filter_metadata={"category": "tops"}
        )
        
        self.assertEqual(len(results["ids"]), 2)
    
    def test_collection_stats(self):
        """Test collection statistics."""
        # Add some items
        for i in range(5):
            embedding = np.random.rand(512).astype(np.float32)
            metadata = {"category": f"category_{i % 2}", "style": "casual"}
            self.store.add_item(f"item_{i}", embedding, metadata)
        
        stats = self.store.get_collection_stats()
        
        self.assertEqual(stats["total_items"], 5)
        self.assertIn("categories", stats)

class TestClaudeClient(unittest.TestCase):
    """Test Claude LLM client (requires API key)."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Skip if no API key
        if not os.getenv("ANTHROPIC_API_KEY"):
            self.skipTest("ANTHROPIC_API_KEY not set")
        
        self.client = ClaudeFashionAnalyst()
        
        # Create test image
        self.temp_dir = tempfile.mkdtemp()
        self.test_image_path = os.path.join(self.temp_dir, "test.jpg")
        test_image = Image.new('RGB', (224, 224), color='blue')
        test_image.save(self.test_image_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        if hasattr(self, 'temp_dir'):
            shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_analyze_single_item(self):
        """Test single item analysis."""
        result = self.client.analyze_single_item(
            image=self.test_image_path,
            context="This is a test image"
        )
        
        self.assertTrue(result["success"])
        self.assertIn("analysis", result)
    
    def test_style_advice(self):
        """Test style advice generation."""
        result = self.client.get_styling_advice(
            user_query="How should I style a blue top?",
            context_items=[],
            user_preferences={"style": "casual"}
        )
        
        self.assertTrue(result["success"])
        self.assertIn("advice", result)

if __name__ == "__main__":
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test cases
    suite.addTests(loader.loadTestsFromTestCase(TestFashionRAG))
    suite.addTests(loader.loadTestsFromTestCase(TestVectorStore))
    
    # Only add Claude tests if API key is available
    if os.getenv("ANTHROPIC_API_KEY"):
        suite.addTests(loader.loadTestsFromTestCase(TestClaudeClient))
    else:
        print("Skipping Claude tests - ANTHROPIC_API_KEY not set")
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print(f"\nTests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.failures:
        print("\nFailures:")
        for test, traceback in result.failures:
            print(f"  {test}: {traceback}")
    
    if result.errors:
        print("\nErrors:")
        for test, traceback in result.errors:
            print(f"  {test}: {traceback}")
