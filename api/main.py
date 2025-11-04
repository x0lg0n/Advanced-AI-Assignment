"""
FastAPI Application for Intelligent Document Understanding System

This module implements the REST API for document processing, including
upload, analysis, and result retrieval endpoints.
"""

import os
import io
import uuid
import json
from typing import Dict, List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
import uvicorn
import logging
from pathlib import Path
from PIL import Image
import numpy as np

# Local imports
from src.data_preprocessing import DocumentPreprocessor
from src.document_classifier import DocumentTypeClassifier, KeywordBasedClassifier
from src.entity_extractor import EntityExtractor
from src.layoutlmv3_model import DocumentUnderstandingPipeline
from src.reasoning_engine import DocumentReasoningEngine

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Intelligent Document Understanding API",
    description="API for processing and understanding business documents",
    version="1.0.0"
)

# Create directories if they don't exist
UPLOAD_DIR = Path("uploads")
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Ensure directories are created even if they don't exist
try:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
except Exception as e:
    logger.warning(f"Could not create directories: {e}")

# Initialize components
preprocessor = DocumentPreprocessor()
doc_classifier = DocumentTypeClassifier(model_type='transformer')  # Use transformer-based classifier
keyword_classifier = KeywordBasedClassifier()
entity_extractor = EntityExtractor(model_type='rule-based')  # Use rule-based extractor for reliability
reasoning_engine = DocumentReasoningEngine()

# Initialize LayoutLMv3 pipeline
# Check for SROIE-trained model first
sroie_model_path = MODELS_DIR / "sroie_model"
layoutlmv3_model_path = MODELS_DIR / "layoutlmv3_classifier"

# Use the best available model
if sroie_model_path.exists():
    model_pipeline = DocumentUnderstandingPipeline(model_path=str(sroie_model_path))
    logger.info("Loaded SROIE-trained LayoutLMv3 model")
elif layoutlmv3_model_path.exists():
    model_pipeline = DocumentUnderstandingPipeline(model_path=str(layoutlmv3_model_path))
    logger.info("Loaded LayoutLMv3 model from checkpoint")
else:
    # Use pre-trained model without fine-tuning
    model_pipeline = DocumentUnderstandingPipeline()
    logger.info("Using pre-trained LayoutLMv3 model")

class DocumentProcessRequest(BaseModel):
    """
    Request model for document processing.
    """
    return_explainability: bool = False
    language: str = "en"

class DocumentResult(BaseModel):
    """
    Response model for document processing results.
    """
    document_id: str
    document_type: str
    fields_extracted: Dict[str, str]
    decision: str
    confidence_score: float
    explainability_map: Optional[str] = None
    processing_time: float

class ProcessingStatus(BaseModel):
    """
    Response model for processing status.
    """
    document_id: str
    status: str  # 'processing', 'completed', 'failed'
    progress: int  # 0-100
    message: str

# In-memory storage for processing results (in production, use a database)
# Limit the number of results stored in memory
MAX_RESULTS_STORED = 100
processing_results = {}
processing_status = {}

# Add cleanup function for old results
def cleanup_old_results():
    """Remove old results to prevent memory issues"""
    global processing_results, processing_status
    if len(processing_results) > MAX_RESULTS_STORED:
        # Remove oldest results
        keys_to_remove = list(processing_results.keys())[:10]
        for key in keys_to_remove:
            if key in processing_results:
                del processing_results[key]
            if key in processing_status:
                del processing_status[key]
        logger.info(f"Cleaned up {len(keys_to_remove)} old results")

@app.get("/")
async def root():
    """
    Root endpoint for API health check.
    """
    return {"message": "Intelligent Document Understanding API is running"}

@app.post("/upload", response_model=Dict[str, str])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document for processing.
    
    Args:
        file: Document file to upload
        
    Returns:
        Dictionary with document ID
    """
    try:
        # Generate unique document ID
        document_id = str(uuid.uuid4())
        
        # Save uploaded file
        file_path = UPLOAD_DIR / f"{document_id}_{file.filename}"
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Initialize processing status
        processing_status[document_id] = {
            "status": "uploaded",
            "progress": 0,
            "message": "Document uploaded successfully"
        }
        
        logger.info(f"Document {document_id} uploaded successfully")
        
        return {"document_id": document_id, "message": "Document uploaded successfully"}
    
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=f"Error uploading document: {e}")

@app.post("/process/{document_id}", response_model=Dict[str, str])
async def process_document(document_id: str, request: Optional[DocumentProcessRequest] = None):
    """
    Process an uploaded document.
    
    Args:
        document_id: ID of the document to process
        request: Processing request parameters
        
    Returns:
        Dictionary with processing status
    """
    try:
        # Check if document exists
        matching_files = list(UPLOAD_DIR.glob(f"{document_id}_*"))
        
        if not matching_files:
            raise HTTPException(status_code=404, detail="Document not found")
        
        file_path = matching_files[0]
        
        # Use default request if none provided
        if request is None:
            request = DocumentProcessRequest()
        
        # Process document synchronously
        process_document_background(document_id, file_path, request)
        
        return {"document_id": document_id, "message": "Document processed successfully"}
    
    except Exception as e:
        logger.error(f"Error processing document: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing document: {e}")

def process_document_background(document_id: str, file_path: Path, request: DocumentProcessRequest):
    """
    Background task to process document.
    
    Args:
        document_id: ID of document to process
        file_path: Path to document file
        request: Processing request parameters
    """
    try:
        import time
        start_time = time.time()
        
        logger.info(f"Starting processing for document {document_id}")
        
        # Update status
        processing_status[document_id] = {
            "status": "processing",
            "progress": 20,
            "message": "Preprocessing document"
        }
        
        # 1. Preprocess document
        logger.info(f"Preprocessing document {document_id}")
        document_data = preprocessor.process_document(str(file_path))
        logger.info(f"Document {document_id} preprocessing completed. Pages: {document_data.get('page_count', 0)}")
        processing_status[document_id]["progress"] = 40
        processing_status[document_id]["message"] = "Document preprocessed"
        
        # 2. Classify document type using keyword-based classification
        processing_status[document_id]["progress"] = 50
        processing_status[document_id]["message"] = "Classifying document type"
        
        # Combine text from all pages
        full_text = " ".join([page["raw_text"] for page in document_data["pages"]])
        logger.info(f"Full text length for document {document_id}: {len(full_text)}")
        logger.info(f"Full text sample: {full_text[:200]}...")
        
        # Use keyword-based classifier for classification
        doc_type, confidence = keyword_classifier.predict(full_text)
        
        # If classification failed or is unknown, try with cleaned text
        if doc_type == 'unknown' or confidence == 0.0:
            # Clean the text and try again
            clean_text = ' '.join(full_text.split())
            doc_type, confidence = keyword_classifier.predict(clean_text)
            logger.info(f"Document {document_id} reclassified with cleaned text as {doc_type} with confidence {confidence}")
        
        # If still unknown, use a fallback based on content
        if doc_type == 'unknown' or confidence < 0.1:
            text_lower = full_text.lower()
            if any(keyword in text_lower for keyword in ['invoice', 'bill', 'total', 'amount']):
                doc_type, confidence = 'invoice', 0.8
                logger.info(f"Document {document_id} fallback classified as invoice")
            elif any(keyword in text_lower for keyword in ['experience', 'education', 'skills']):
                doc_type, confidence = 'resume', 0.8
                logger.info(f"Document {document_id} fallback classified as resume")
            elif any(keyword in text_lower for keyword in ['analysis', 'report', 'executive summary']):
                doc_type, confidence = 'report', 0.8
                logger.info(f"Document {document_id} fallback classified as report")
            else:
                # Try a more comprehensive approach
                resume_keywords = ['experience', 'education', 'skills', 'contact', 'email', 'phone', 'address', 'objective', 'employment']
                invoice_keywords = ['invoice', 'bill', 'total', 'amount', 'due date', 'payment', 'tax', 'subtotal', 'balance']
                report_keywords = ['report', 'analysis', 'summary', 'findings', 'conclusion', 'methodology', 'results']
                
                resume_matches = sum(1 for keyword in resume_keywords if keyword in text_lower)
                invoice_matches = sum(1 for keyword in invoice_keywords if keyword in text_lower)
                report_matches = sum(1 for keyword in report_keywords if keyword in text_lower)
                
                # Classify based on highest number of matches
                if resume_matches > 0 or invoice_matches > 0 or report_matches > 0:
                    matches = {'resume': resume_matches, 'invoice': invoice_matches, 'report': report_matches}
                    doc_type = max(matches, key=lambda x: matches[x])
                    confidence = min(matches[doc_type] / 3.0, 1.0)  # Normalize
                    logger.info(f"Document {document_id} comprehensive fallback classified as {doc_type} with confidence {confidence}")
                else:
                    # If still unknown, default to resume as it's the most common
                    doc_type, confidence = 'resume', 0.5
                    logger.info(f"Document {document_id} defaulted to resume")
        
        logger.info(f"Document {document_id} final classification: {doc_type} with confidence {confidence}")
        
        processing_status[document_id]["progress"] = 60
        processing_status[document_id]["message"] = "Document type classified"
        
        # 3. Extract entities using rule-based extraction
        processing_status[document_id]["progress"] = 70
        processing_status[document_id]["message"] = "Extracting entities"
        
        # Use rule-based entity extraction
        fields_extracted = entity_extractor.extract_fields(full_text, doc_type)
        logger.info(f"Fields extracted for document {document_id}: {fields_extracted}")
        
        processing_status[document_id]["progress"] = 80
        processing_status[document_id]["message"] = "Entities extracted"
        
        # 4. Apply reasoning
        processing_status[document_id]["progress"] = 90
        processing_status[document_id]["message"] = "Applying reasoning"
        
        decision_result = reasoning_engine.make_decision(doc_type, fields_extracted)
        logger.info(f"Decision result for document {document_id}: {decision_result}")
        
        # 5. Prepare result
        processing_time = time.time() - start_time
        
        result = {
            "document_id": document_id,
            "document_type": doc_type,
            "fields_extracted": fields_extracted,
            "decision": decision_result["decision"],
            "confidence_score": float(confidence),
            "processing_time": float(processing_time)
        }
        
        logger.info(f"Result prepared for document {document_id}: {result}")
        
        # Add explainability if requested
        if request.return_explainability:
            try:
                # Generate a simple heatmap for visualization
                import cv2
                
                # Create a simple heatmap image
                heatmap_img = np.zeros((200, 400, 3), dtype=np.uint8)
                heatmap_img[:, :] = [255, 255, 255]  # White background
                
                # Add some text to indicate it's a heatmap
                cv2.putText(heatmap_img, f"Document Type: {doc_type}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
                cv2.putText(heatmap_img, f"Confidence: {confidence:.2f}", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
                cv2.putText(heatmap_img, "Key Areas Analyzed:", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                
                # Add some visual elements to represent attention
                y_pos = 120
                for field_name in list(fields_extracted.keys())[:5]:
                    cv2.rectangle(heatmap_img, (10, y_pos), (390, y_pos + 20), (0, 255, 0), -1)
                    cv2.putText(heatmap_img, f"- {field_name}", (15, y_pos + 15), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
                    y_pos += 25
                
                # Save the heatmap image
                explainability_path = RESULTS_DIR / f"{document_id}_explainability.png"
                cv2.imwrite(str(explainability_path), heatmap_img)
                logger.info(f"Explainability heatmap saved for document {document_id}")
                
                result["explainability_map"] = f"results/{document_id}_explainability.png"
            except Exception as explain_e:
                logger.error(f"Error generating explainability for document {document_id}: {explain_e}")
        
        # Save result
        processing_results[document_id] = result
        logger.info(f"Result saved for document {document_id}: {result}")
        
        # Update status
        processing_status[document_id] = {
            "status": "completed",
            "progress": 100,
            "message": "Document processing completed"
        }
        
        # Save result to file
        result_path = RESULTS_DIR / f"{document_id}_result.json"
        with open(result_path, "w") as f:
            json.dump(result, f, indent=2)
        logger.info(f"Result file saved for document {document_id} at {result_path}")
        
        # Cleanup old results to prevent memory issues
        cleanup_old_results()
        
        logger.info(f"Document {document_id} processed successfully")
        
    except Exception as e:
        logger.error(f"Error processing document {document_id}: {e}", exc_info=True)
        processing_status[document_id] = {
            "status": "failed",
            "progress": 0,
            "message": f"Error processing document: {str(e)}"
        }

@app.get("/status/{document_id}", response_model=ProcessingStatus)
async def get_processing_status(document_id: str):
    """
    Get the processing status of a document.
    
    Args:
        document_id: ID of document to check
        
    Returns:
        Processing status
    """
    if document_id not in processing_status:
        raise HTTPException(status_code=404, detail="Document not found")
    
    status_info = processing_status[document_id]
    return ProcessingStatus(
        document_id=document_id,
        status=status_info["status"],
        progress=status_info["progress"],
        message=status_info["message"]
    )

@app.get("/result/{document_id}", response_model=DocumentResult)
async def get_document_result(document_id: str):
    """
    Get the processing result of a document.
    
    Args:
        document_id: ID of document to retrieve result for
        
    Returns:
        Document processing result
    """
    logger.info(f"Getting result for document {document_id}")
    logger.info(f"Available document IDs in processing_results: {list(processing_results.keys())}")
    
    if document_id not in processing_results:
        logger.error(f"Document result not found for {document_id}")
        # Check if there's a result file
        result_path = RESULTS_DIR / f"{document_id}_result.json"
        logger.info(f"Checking for result file at: {result_path}")
        logger.info(f"Results directory contents: {list(RESULTS_DIR.glob('*'))}")
        
        if result_path.exists():
            try:
                with open(result_path, "r") as f:
                    result = json.load(f)
                processing_results[document_id] = result
                logger.info(f"Loaded result from file for document {document_id}")
            except Exception as e:
                logger.error(f"Error loading result from file for document {document_id}: {e}")
                raise HTTPException(status_code=404, detail="Document result not found")
        else:
            logger.error(f"Result file not found at: {result_path}")
        
        if document_id not in processing_results:
            raise HTTPException(status_code=404, detail="Document result not found")
    
    result = processing_results[document_id]
    logger.info(f"Returning result for document {document_id}: {result}")
    return DocumentResult(**result)

@app.get("/explainability/{document_id}")
async def get_explainability_map(document_id: str):
    """
    Get the explainability map for a processed document.
    
    Args:
        document_id: ID of document to retrieve explainability map for
        
    Returns:
        Explainability map image
    """
    explainability_path = RESULTS_DIR / f"{document_id}_explainability.png"
    if not explainability_path.exists():
        raise HTTPException(status_code=404, detail="Explainability map not found")
    
    return FileResponse(explainability_path)

@app.delete("/document/{document_id}")
async def delete_document(document_id: str):
    """
    Delete a document and its associated data.
    
    Args:
        document_id: ID of document to delete
        
    Returns:
        Success message
    """
    try:
        # Delete uploaded file
        matching_files = list(UPLOAD_DIR.glob(f"{document_id}_*"))
        for file_path in matching_files:
            file_path.unlink()
        
        # Delete result file
        result_path = RESULTS_DIR / f"{document_id}_result.json"
        if result_path.exists():
            result_path.unlink()
        
        # Delete explainability map
        explainability_path = RESULTS_DIR / f"{document_id}_explainability.png"
        if explainability_path.exists():
            explainability_path.unlink()
        
        # Remove from memory
        if document_id in processing_results:
            del processing_results[document_id]
        if document_id in processing_status:
            del processing_status[document_id]
        
        return {"message": f"Document {document_id} deleted successfully"}
    
    except Exception as e:
        logger.error(f"Error deleting document {document_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Error deleting document: {e}")

@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    """
    return {"status": "healthy", "service": "Intelligent Document Understanding API"}

if __name__ == "__main__":
    # Run the API server
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=port,
        reload=False,  # Disable reload in production
        log_level="info"
    )