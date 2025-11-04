"""
Test script to verify the core functionality of the document understanding system.
"""

import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_preprocessing import DocumentPreprocessor
from document_classifier import KeywordBasedClassifier
from entity_extractor import EntityExtractor
from reasoning_engine import DocumentReasoningEngine

def test_system():
    """Test the core components of the system."""
    print("Testing Document Understanding System Components...")
    
    # Test 1: Document Classifier
    print("\n1. Testing Document Classifier...")
    classifier = KeywordBasedClassifier()
    
    invoice_text = "Invoice No: INV-2025-321, Total Amount: ₹58,400, Vendor: ABC Solutions Pvt Ltd"
    doc_type, confidence = classifier.predict(invoice_text)
    print(f"   Invoice classification: {doc_type} (confidence: {confidence:.2f})")
    
    resume_text = "Experience: Software Engineer at XYZ Corp. Education: B.Tech in Computer Science"
    doc_type, confidence = classifier.predict(resume_text)
    print(f"   Resume classification: {doc_type} (confidence: {confidence:.2f})")
    
    report_text = "Executive Summary: This report analyzes Q3 sales data and provides recommendations"
    doc_type, confidence = classifier.predict(report_text)
    print(f"   Report classification: {doc_type} (confidence: {confidence:.2f})")
    
    # Test 2: Entity Extractor
    print("\n2. Testing Entity Extractor...")
    extractor = EntityExtractor(model_type='rule-based')
    
    invoice_fields = extractor.extract_fields(invoice_text, 'invoice')
    print(f"   Extracted invoice fields: {invoice_fields}")
    
    # Test 3: Reasoning Engine
    print("\n3. Testing Reasoning Engine...")
    reasoning_engine = DocumentReasoningEngine()
    
    decision = reasoning_engine.make_decision('invoice', invoice_fields)
    print(f"   Invoice decision: {decision['decision']} (confidence: {decision['confidence']:.2f})")
    
    print("\nAll tests completed successfully!")

if __name__ == "__main__":
    test_system()