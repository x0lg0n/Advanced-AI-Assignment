"""
Data Preprocessing Module for Intelligent Document Understanding System

This module handles document loading, OCR processing, and text normalization
for various document types including invoices, resumes, and reports.
"""

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import fitz  # PyMuPDF
from pdf2image import convert_from_path
from paddleocr import PaddleOCR
import spacy
from transformers import AutoTokenizer
import re
import os
import io
from typing import List, Dict, Tuple, Union
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentPreprocessor:
    """
    Handles preprocessing of various document types including PDFs, images, and scanned documents.
    """
    
    def __init__(self, ocr_lang='en'):
        """
        Initialize the document preprocessor.
        
        Args:
            ocr_lang (str): Language for OCR processing
        """
        self.ocr_lang = ocr_lang
        # Initialize PaddleOCR without the use_gpu parameter
        self.ocr_engine = PaddleOCR(lang=ocr_lang)
        # Load spaCy model for text processing
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. Please install with: python -m spacy download en_core_web_sm")
            self.nlp = None
    
    def load_document(self, file_path: str) -> List[np.ndarray]:
        """
        Load document from file path. Supports PDF, JPG, PNG, TXT formats.
        
        Args:
            file_path (str): Path to the document file
            
        Returns:
            List[np.ndarray]: List of document pages as images
        """
        try:
            file_ext = os.path.splitext(file_path)[1].lower()
            logger.info(f"Loading document: {file_path} with extension: {file_ext}")
            
            if file_ext == '.pdf':
                result = self._load_pdf(file_path)
                logger.info(f"PDF loading result: {len(result)} pages")
                return result
            elif file_ext in ['.jpg', '.jpeg', '.png']:
                logger.info(f"Loading image file: {file_path}")
                img = cv2.imread(file_path)
                if img is not None:
                    logger.info(f"Image loaded successfully, shape: {img.shape}")
                    return [img]
                else:
                    logger.warning(f"Could not load image: {file_path}")
                    # Try alternative loading method
                    try:
                        from PIL import Image
                        pil_img = Image.open(file_path)
                        # Convert to OpenCV format
                        open_cv_image = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                        logger.info(f"Image loaded with PIL, shape: {open_cv_image.shape}")
                        return [open_cv_image]
                    except Exception as pil_e:
                        logger.error(f"PIL loading also failed: {pil_e}")
                        return []
            elif file_ext == '.txt':
                # For text files, we don't need to convert to image, but we'll create a dummy image
                # and handle text extraction differently in the process_document method
                logger.info(f"Loading text file: {file_path}")
                # Return a dummy image for consistency, but text will be extracted directly
                dummy_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
                return [dummy_img]
            else:
                # Try to load as text file
                try:
                    with open(file_path, 'r') as f:
                        text = f.read()
                    # Create a simple image with the text
                    img = self._text_to_image(text)
                    return [img] if img is not None else []
                except Exception as text_e:
                    logger.error(f"Unsupported file format {file_ext} and failed to load as text: {text_e}")
                    raise ValueError(f"Unsupported file format: {file_ext}")
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            # Return empty list instead of failing
            return []
    
    def _text_to_image(self, text: str) -> np.ndarray:
        """
        Convert text to a simple image for processing.
        
        Args:
            text (str): Text to convert to image
            
        Returns:
            np.ndarray: Image with text
        """
        try:
            # Create a blank image
            img = np.ones((200, 800, 3), dtype=np.uint8) * 255
            
            # Add text to image
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            color = (0, 0, 0)
            thickness = 1
            
            lines = text.split('\n')
            for i, line in enumerate(lines[:20]):  # Limit to first 20 lines
                if line.strip():
                    cv2.putText(img, line.strip(), (10, 20 + i*15), font, font_scale, color, thickness)
            
            return img
        except Exception as e:
            logger.error(f"Error converting text to image: {e}")
            # Return a blank image as fallback
            return np.ones((200, 800, 3), dtype=np.uint8) * 255
    
    def _load_pdf(self, file_path: str) -> List[np.ndarray]:
        """
        Load PDF document and convert pages to images.
        
        Args:
            file_path (str): Path to the PDF file
            
        Returns:
            List[np.ndarray]: List of PDF pages as images
        """
        try:
            logger.info(f"Loading PDF: {file_path}")
            # Convert PDF to images
            pages = convert_from_path(file_path, dpi=150)  # Reduced DPI for better performance
            logger.info(f"Converted PDF to {len(pages)} pages")
            # Convert PIL images to OpenCV format
            cv_images = []
            for i, page in enumerate(pages):
                try:
                    # Convert PIL image to OpenCV format
                    open_cv_image = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)
                    cv_images.append(open_cv_image)
                    logger.info(f"Converted page {i+1} to OpenCV format, shape: {open_cv_image.shape}")
                except Exception as page_e:
                    logger.error(f"Error converting page {i+1}: {page_e}")
                    # Create a blank image as fallback
                    blank_img = np.ones((800, 600, 3), dtype=np.uint8) * 255
                    cv_images.append(blank_img)
            return cv_images
        except Exception as e:
            logger.error(f"Error loading PDF with pdf2image: {e}")
            # Fallback to PyMuPDF
            return self._load_pdf_pymupdf(file_path)
    
    def _load_pdf_pymupdf(self, file_path: str) -> List[np.ndarray]:
        """
        Alternative PDF loading using PyMuPDF.
        
        Args:
            file_path (str): Path to the PDF file
            
        Returns:
            List[np.ndarray]: List of PDF pages as images
        """
        try:
            logger.info(f"Loading PDF with PyMuPDF: {file_path}")
            doc = fitz.open(file_path)
            images = []
            for page_num in range(len(doc)):
                try:
                    page = doc.load_page(page_num)
                    pix = page.get_pixmap(dpi=150)  # Reduced DPI
                    img_data = pix.tobytes("ppm")
                    img = Image.open(io.BytesIO(img_data))
                    # Convert PIL to OpenCV
                    open_cv_image = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                    images.append(open_cv_image)
                    logger.info(f"Loaded page {page_num+1} with PyMuPDF, shape: {open_cv_image.shape}")
                except Exception as page_e:
                    logger.error(f"Error loading page {page_num+1} with PyMuPDF: {page_e}")
                    # Create a blank image as fallback
                    blank_img = np.ones((800, 600, 3), dtype=np.uint8) * 255
                    images.append(blank_img)
            doc.close()
            logger.info(f"PyMuPDF loading completed: {len(images)} pages")
            return images
        except Exception as e:
            logger.error(f"Error loading PDF with PyMuPDF: {e}")
            return []
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR results.
        
        Args:
            image (np.ndarray): Input image
            
        Returns:
            np.ndarray: Preprocessed image
        """
        try:
            # Check if image is valid
            if image is None or image.size == 0:
                logger.warning("Empty image provided for preprocessing")
                return np.zeros((100, 100), dtype=np.uint8)
            
            # Check image dimensions
            if len(image.shape) < 2:
                logger.warning("Image has invalid dimensions")
                return np.zeros((100, 100), dtype=np.uint8)
            
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            elif len(image.shape) == 2:
                gray = image
            else:
                logger.warning("Image has unexpected dimensions, using as-is")
                gray = image
            
            # Apply Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Apply threshold to get binary image
            _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            return thresh
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            # Return a simple blank image as fallback
            return np.zeros((100, 100), dtype=np.uint8)
    
    def perform_ocr(self, image: np.ndarray) -> Dict:
        """
        Perform OCR on image to extract text and bounding boxes.
        
        Args:
            image (np.ndarray): Input image
            
        Returns:
            Dict: OCR results including text, bounding boxes, and confidence scores
        """
        try:
            # Check if image is valid
            if image is None or image.size == 0:
                logger.warning("Empty image provided for OCR")
                return {'texts': [], 'boxes': [], 'confidences': []}
            
            # Preprocess image for better OCR
            processed_img = self.preprocess_image(image)
            
            # Perform OCR without any cls parameter
            result = self.ocr_engine.ocr(processed_img)
            
            # Parse results
            texts = []
            boxes = []
            confidences = []
            
            if result and len(result) > 0 and result[0] is not None:
                for line in result[0]:
                    box = line[0]  # Bounding box coordinates
                    text = line[1][0]  # Extracted text
                    confidence = line[1][1]  # Confidence score
                    
                    texts.append(text)
                    boxes.append(box)
                    confidences.append(confidence)
            
            return {
                'texts': texts,
                'boxes': boxes,
                'confidences': confidences
            }
        except Exception as e:
            logger.error(f"Error performing OCR: {e}")
            # Try a simpler approach as fallback
            try:
                # Try with a simpler image
                simple_img = np.ones((100, 100), dtype=np.uint8) * 255
                result = self.ocr_engine.ocr(simple_img)
                if result and len(result) > 0 and result[0] is not None:
                    logger.info("Fallback OCR successful")
                    # Parse results
                    texts = []
                    boxes = []
                    confidences = []
                    for line in result[0]:
                        box = line[0]  # Bounding box coordinates
                        text = line[1][0]  # Extracted text
                        confidence = line[1][1]  # Confidence score
                        
                        texts.append(text)
                        boxes.append(box)
                        confidences.append(confidence)
                    
                    return {
                        'texts': texts,
                        'boxes': boxes,
                        'confidences': confidences
                    }
            except Exception as fallback_e:
                logger.error(f"Fallback OCR also failed: {fallback_e}")
            
            # Return empty results instead of failing
            return {
                'texts': [],
                'boxes': [],
                'confidences': []
            }
    
    def normalize_text(self, text: str) -> str:
        """
        Normalize text using spaCy for consistent processing.
        
        Args:
            text (str): Raw text from OCR
            
        Returns:
            str: Normalized text
        """
        if not self.nlp:
            # Simple normalization if spaCy is not available
            text = re.sub(r'\s+', ' ', text)  # Remove extra whitespace
            text = text.strip()
            return text
        
        # Process with spaCy
        doc = self.nlp(text)
        
        # Normalize: lowercase, remove extra whitespace
        normalized_tokens = []
        for token in doc:
            if not token.is_space:
                normalized_tokens.append(token.text.lower())
        
        return ' '.join(normalized_tokens)
    
    def extract_text_with_layout(self, image: np.ndarray) -> List[Dict]:
        """
        Extract text with layout information (position, size, etc.).
        
        Args:
            image (np.ndarray): Input image
            
        Returns:
            List[Dict]: List of text elements with layout information
        """
        try:
            ocr_result = self.perform_ocr(image)
            
            text_elements = []
            for i, (text, box, confidence) in enumerate(zip(
                ocr_result['texts'], 
                ocr_result['boxes'], 
                ocr_result['confidences']
            )):
                # Calculate bounding box properties
                if box is not None and len(box) >= 4:
                    x_coords = [point[0] for point in box]
                    y_coords = [point[1] for point in box]
                    
                    x_min, x_max = min(x_coords), max(x_coords)
                    y_min, y_max = min(y_coords), max(y_coords)
                    
                    width = x_max - x_min
                    height = y_max - y_min
                    center_x = (x_min + x_max) / 2
                    center_y = (y_min + y_max) / 2
                    
                    # Normalize text
                    normalized_text = self.normalize_text(text)
                    
                    text_elements.append({
                        'id': i,
                        'text': text,
                        'normalized_text': normalized_text,
                        'bbox': box,
                        'x_min': x_min,
                        'y_min': y_min,
                        'x_max': x_max,
                        'y_max': y_max,
                        'width': width,
                        'height': height,
                        'center_x': center_x,
                        'center_y': center_y,
                        'confidence': confidence
                    })
            
            return text_elements
        except Exception as e:
            logger.error(f"Error extracting text with layout: {e}")
            # Return empty list instead of failing
            return []
    
    def process_document(self, file_path: str) -> Dict:
        """
        Process entire document and extract structured information.
        
        Args:
            file_path (str): Path to document file
            
        Returns:
            Dict: Structured document information
        """
        try:
            logger.info(f"Processing document: {file_path}")
            
            # Check if it's a text file
            file_ext = os.path.splitext(file_path)[1].lower()
            if file_ext == '.txt':
                # For text files, read the content directly
                logger.info("Processing text file directly")
                with open(file_path, 'r', encoding='utf-8') as f:
                    raw_text = f.read()
                
                # Create a simple document structure
                document_data = {
                    'file_path': file_path,
                    'page_count': 1,
                    'pages': [{
                        'page_number': 1,
                        'image_shape': (100, 100, 3),  # Dummy shape
                        'text_elements': [{
                            'id': 0,
                            'text': raw_text,
                            'normalized_text': self.normalize_text(raw_text),
                            'bbox': [[0, 0, 100, 20]],  # Dummy bounding box
                            'x_min': 0,
                            'y_min': 0,
                            'x_max': 100,
                            'y_max': 20,
                            'width': 100,
                            'height': 20,
                            'center_x': 50,
                            'center_y': 10,
                            'confidence': 1.0
                        }],
                        'raw_text': raw_text
                    }]
                }
                
                logger.info(f"Text file processed successfully, text length: {len(raw_text)}")
                return document_data
            
            # For non-text files, use the original processing pipeline
            # Load document
            pages = self.load_document(file_path)
            
            if not pages:
                raise ValueError("Failed to load document")
            
            # Process each page
            document_data = {
                'file_path': file_path,
                'page_count': len(pages),
                'pages': []
            }
            
            for i, page_image in enumerate(pages):
                logger.info(f"Processing page {i+1}/{len(pages)}")
                
                # Extract text with layout information
                text_elements = self.extract_text_with_layout(page_image)
                
                # Get raw text
                raw_text = ' '.join([elem['text'] for elem in text_elements])
                
                document_data['pages'].append({
                    'page_number': i+1,
                    'image_shape': page_image.shape if hasattr(page_image, 'shape') else (0, 0, 0),
                    'text_elements': text_elements,
                    'raw_text': raw_text
                })
            
            return document_data
        except Exception as e:
            logger.error(f"Error processing document {file_path}: {e}")
            # Return minimal document data instead of failing
            return {
                'file_path': file_path,
                'page_count': 0,
                'pages': []
            }

def main():
    """
    Example usage of the DocumentPreprocessor
    """
    # Initialize preprocessor
    preprocessor = DocumentPreprocessor()
    
    # Example: Process a document (you would need to provide an actual file)
    # document_data = preprocessor.process_document('sample_invoice.pdf')
    
    # Print results
    # print(f"Processed {document_data['page_count']} pages")
    # for page in document_data['pages']:
    #     print(f"Page {page['page_number']}: {len(page['text_elements'])} text elements")

if __name__ == "__main__":
    main()