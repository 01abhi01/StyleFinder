"""
Pipeline orchestrator for the complete fashion data pipeline
Handles scraping -> processing -> ingestion workflow
"""
import asyncio
import logging
from pathlib import Path
import time
from typing import Optional
import schedule
import threading

from .scraper import FashionScrapingOrchestrator
from .processor import DataProcessor
from .ingestion import IngestionOrchestrator

logger = logging.getLogger(__name__)

class FashionDataPipeline:
    """Complete pipeline orchestrator"""
    
    def __init__(self):
        self.scraper = FashionScrapingOrchestrator()
        self.processor = DataProcessor()
        self.ingestion_orchestrator = IngestionOrchestrator()
        
        # Ensure directories exist
        Path("data/raw_products").mkdir(parents=True, exist_ok=True)
        Path("data/processed").mkdir(parents=True, exist_ok=True)
        Path("data/images").mkdir(parents=True, exist_ok=True)
        Path("logs").mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self._setup_logging()
    
    def _setup_logging(self):
        """Setup comprehensive logging"""
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        
        # File handler
        file_handler = logging.FileHandler('logs/fashion_pipeline.log')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter(log_format))
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(logging.Formatter(log_format))
        
        # Configure loggers
        for logger_name in ['__main__', 'src.data_pipeline', '']:
            log = logging.getLogger(logger_name)
            log.setLevel(logging.INFO)
            log.addHandler(file_handler)
            log.addHandler(console_handler)
    
    async def run_complete_pipeline(self, skip_scraping: bool = False) -> bool:
        """Run the complete data pipeline"""
        logger.info("🚀 Starting complete fashion data pipeline")
        start_time = time.time()
        
        try:
            # Step 1: Scraping (optional)
            if not skip_scraping:
                logger.info("📥 Step 1: Scraping fashion products")
                products = await self.scraper.scrape_all_sites()
                
                if not products:
                    logger.error("No products scraped, aborting pipeline")
                    return False
                
                raw_file = self.scraper.save_raw_data(products)
                logger.info(f"✅ Scraped {len(products)} products to {raw_file}")
            else:
                # Use latest raw file
                raw_files = list(Path("data/raw_products").glob("*.json"))
                if not raw_files:
                    logger.error("No raw data files found and scraping skipped")
                    return False
                raw_file = max(raw_files, key=lambda p: p.stat().st_mtime)
                logger.info(f"📁 Using existing raw data: {raw_file}")
            
            # Step 2: Processing
            logger.info("🔄 Step 2: Processing and cleaning data")
            processed_products = await self.processor.process_raw_data(str(raw_file))
            
            if not processed_products:
                logger.error("No products processed, aborting pipeline")
                return False
            
            processed_file = self.processor.save_processed_data(processed_products)
            logger.info(f"✅ Processed {len(processed_products)} products to {processed_file}")
            
            # Step 3: Ingestion
            logger.info("💾 Step 3: Ingesting into ChromaDB")
            success = await self.ingestion_orchestrator.pipeline.ingest_processed_data(str(processed_file))
            
            if not success:
                logger.error("Failed to ingest data into ChromaDB")
                return False
            
            # Pipeline completion
            end_time = time.time()
            duration = end_time - start_time
            
            logger.info(f"🎉 Pipeline completed successfully in {duration:.2f} seconds")
            logger.info(f"📊 Final stats: {len(processed_products)} products in ChromaDB")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Pipeline failed: {e}")
            return False
    
    async def incremental_update(self) -> bool:
        """Run incremental update (new products only)"""
        logger.info("🔄 Running incremental update")
        
        try:
            # Scrape new products
            products = await self.scraper.scrape_all_sites()
            
            if not products:
                logger.info("No new products found")
                return True
            
            # Process and ingest
            raw_file = self.scraper.save_raw_data(products, f"incremental_{int(time.time())}.json")
            success = await self.ingestion_orchestrator.ingest_from_raw(str(raw_file))
            
            if success:
                logger.info(f"✅ Incremental update completed: {len(products)} new products")
            else:
                logger.error("❌ Incremental update failed")
            
            return success
            
        except Exception as e:
            logger.error(f"Error in incremental update: {e}")
            return False
    
    def get_pipeline_stats(self) -> dict:
        """Get current pipeline statistics"""
        stats = {
            'raw_files': len(list(Path("data/raw_products").glob("*.json"))),
            'processed_files': len(list(Path("data/processed").glob("*.json"))),
            'image_files': len(list(Path("data/images").glob("*"))),
            'chroma_count': 0
        }
        
        try:
            # Get ChromaDB count
            import sys
            import os
            sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            try:
                from vector_store.chroma_store import ChromaFashionStore
            except ImportError:
                from src.vector_store.chroma_store import ChromaFashionStore
            
            store = ChromaFashionStore()
            stats['chroma_count'] = store.collection.count()
        except Exception as e:
            logger.warning(f"Could not get ChromaDB stats: {e}")
        
        return stats

class ScheduledPipeline:
    """Handles scheduled pipeline runs"""
    
    def __init__(self):
        self.pipeline = FashionDataPipeline()
        self.is_running = False
        
    def start_scheduler(self):
        """Start the scheduled pipeline"""
        logger.info("📅 Starting scheduled pipeline")
        
        # Schedule full pipeline daily at 2 AM
        schedule.every().day.at("02:00").do(self._run_daily_pipeline)
        
        # Schedule incremental updates every 6 hours
        schedule.every(6).hours.do(self._run_incremental_update)
        
        # Start scheduler in separate thread
        self.is_running = True
        scheduler_thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        scheduler_thread.start()
        
        logger.info("✅ Scheduler started")
    
    def stop_scheduler(self):
        """Stop the scheduled pipeline"""
        self.is_running = False
        schedule.clear()
        logger.info("🛑 Scheduler stopped")
    
    def _scheduler_loop(self):
        """Main scheduler loop"""
        while self.is_running:
            schedule.run_pending()
            time.sleep(60)  # Check every minute
    
    def _run_daily_pipeline(self):
        """Run daily full pipeline"""
        logger.info("🌅 Running scheduled daily pipeline")
        asyncio.run(self.pipeline.run_complete_pipeline(skip_scraping=False))
    
    def _run_incremental_update(self):
        """Run incremental update"""
        logger.info("⏰ Running scheduled incremental update")
        asyncio.run(self.pipeline.incremental_update())

# CLI Interface
async def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Fashion Data Pipeline")
    parser.add_argument('--mode', choices=['full', 'incremental', 'process-only', 'stats'], 
                       default='full', help='Pipeline mode')
    parser.add_argument('--skip-scraping', action='store_true', 
                       help='Skip scraping and use existing raw data')
    parser.add_argument('--schedule', action='store_true', 
                       help='Start scheduled pipeline')
    
    args = parser.parse_args()
    
    pipeline = FashionDataPipeline()
    
    if args.schedule:
        scheduled = ScheduledPipeline()
        scheduled.start_scheduler()
        
        logger.info("Scheduler running. Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            scheduled.stop_scheduler()
            logger.info("Pipeline scheduler stopped")
    
    elif args.mode == 'full':
        success = await pipeline.run_complete_pipeline(skip_scraping=args.skip_scraping)
        exit(0 if success else 1)
    
    elif args.mode == 'incremental':
        success = await pipeline.incremental_update()
        exit(0 if success else 1)
    
    elif args.mode == 'process-only':
        # Process latest raw data
        raw_files = list(Path("data/raw_products").glob("*.json"))
        if raw_files:
            latest_file = max(raw_files, key=lambda p: p.stat().st_mtime)
            processed_products = await pipeline.processor.process_raw_data(str(latest_file))
            pipeline.processor.save_processed_data(processed_products)
            logger.info(f"Processed {len(processed_products)} products")
        else:
            logger.error("No raw data files found")
            exit(1)
    
    elif args.mode == 'stats':
        stats = pipeline.get_pipeline_stats()
        print("\n📊 Pipeline Statistics:")
        print(f"Raw files: {stats['raw_files']}")
        print(f"Processed files: {stats['processed_files']}")
        print(f"Image files: {stats['image_files']}")
        print(f"ChromaDB items: {stats['chroma_count']}")

if __name__ == "__main__":
    asyncio.run(main())
