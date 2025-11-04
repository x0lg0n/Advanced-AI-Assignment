"""
Entity Extractor Module for Intelligent Document Understanding System

This module implements Named Entity Recognition (NER) and key information extraction
for different document types including invoices, resumes, and reports.
"""

import re
import spacy
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from typing import List, Dict, Tuple, Union
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EntityExtractor:
    """
    Extracts entities and key information from documents using rule-based and ML approaches.
    """
    
    def __init__(self, model_type: str = 'spacy'):
        """
        Initialize the entity extractor.
        
        Args:
            model_type (str): Type of model to use ('spacy', 'transformer', or 'rule-based')
        """
        self.model_type = model_type
        
        # Always initialize patterns for fallback
        self.patterns = self._define_patterns()
        
        if model_type == 'spacy':
            self._init_spacy_model()
        elif model_type == 'transformer':
            self._init_transformer_model()
        # For rule-based, patterns are already initialized above
    
    def _init_spacy_model(self):
        """
        Initialize spaCy NER model.
        """
        try:
            self.nlp = spacy.load("en_core_web_sm")
            logger.info("spaCy model initialized successfully")
        except OSError:
            logger.warning("spaCy model not found. Please install with: python -m spacy download en_core_web_sm")
            self.model_type = 'rule-based'
    
    def _init_transformer_model(self):
        """
        Initialize transformer-based NER model.
        """
        try:
            # Fallback to rule-based extraction due to pipeline initialization issues
            logger.warning("Transformer model initialization skipped due to pipeline issues. Falling back to rule-based extraction.")
            self.model_type = 'rule-based'
        except Exception as e:
            logger.error(f"Error initializing transformer model: {e}")
            # Fallback to rule-based
            self.model_type = 'rule-based'
    
    def _define_patterns(self) -> Dict[str, Dict[str, re.Pattern]]:
        """
        Define regex patterns for rule-based entity extraction.
        
        Returns:
            Dict: Dictionary of patterns for different document types
        """
        patterns = {
            'invoice': {
                'invoice_number': re.compile(r'(?:invoice\s*(?:no\.?|number)\s*[:\-]?\s*)([A-Z0-9\-\/]+)', re.IGNORECASE),
                'total_amount': re.compile(r'(?:total|amount\s*due)\s*[:\-]?\s*[₹$€£]?\s*([\d,]+\.?\d*)', re.IGNORECASE),
                'vendor': re.compile(r'(?:vendor|supplier)\s*[:\-]?\s*([A-Z][A-Za-z\s&]+(?:Pvt\.?\s*Ltd\.?|LLC|Inc\.?|Corp\.?))', re.IGNORECASE),
                'date': re.compile(r'(?:date|invoice\s*date)\s*[:\-]?\s*(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})', re.IGNORECASE),
                'due_date': re.compile(r'(?:due\s*date)\s*[:\-]?\s*(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})', re.IGNORECASE)
            },
            'resume': {
                'name': re.compile(r'^([A-Z][a-z]+\s+[A-Z][a-z]+(?:\s+[A-Z]\.?)?)', re.MULTILINE),
                'email': re.compile(r'([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})'),
                'phone': re.compile(r'(\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})'),
                'degree': re.compile(r'(?:bachelor|master|ph\.?d|m\.?sc|b\.?tech)\W*s?(?:\s+in\s+)?([a-zA-Z\s]+)', re.IGNORECASE),
                'university': re.compile(r'([A-Z][A-Za-z\s]+(?:University|College|Institute))', re.IGNORECASE),
                'company': re.compile(r'([A-Z][A-Za-z\s&]+(?:Pvt\.?\s*Ltd\.?|LLC|Inc\.?|Corp\.?))', re.IGNORECASE),
                'skill': re.compile(r'(?:skills?\s*[:\-]?\s*)([a-zA-Z\s,]+)', re.IGNORECASE)
            },
            'report': {
                'title': re.compile(r'^(.+?)\s*(?:report|analysis)', re.IGNORECASE),
                'author': re.compile(r'(?:author|prepared\s+by)\s*[:\-]?\s*([A-Z][a-z]+\s+[A-Z][a-z]+)', re.IGNORECASE),
                'date': re.compile(r'(?:date|published)\s*[:\-]?\s*(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})', re.IGNORECASE),
                'section': re.compile(r'^(?:\d+\.|\w+)\s+(.+?)\s*$', re.MULTILINE)
            }
        }
        return patterns
    
    def _spacy_extract(self, text: str, doc_type: str = 'general') -> Dict[str, List[Dict]]:
        """
        Extract entities using spaCy NER model.
        
        Args:
            text (str): Document text
            doc_type (str): Document type for context
            
        Returns:
            Dict: Extracted entities
        """
        doc = self.nlp(text)
        entities = {}
        
        # Standard NER entities
        for ent in doc.ents:
            if ent.label_ not in entities:
                entities[ent.label_] = []
            entities[ent.label_].append({
                'text': ent.text,
                'start': ent.start_char,
                'end': ent.end_char,
                'label': ent.label_
            })
        
        # Custom extraction based on document type
        if doc_type in self.patterns:
            for entity_type, pattern in self.patterns[doc_type].items():
                matches = pattern.findall(text)
                if matches:
                    if entity_type not in entities:
                        entities[entity_type] = []
                    for match in matches:
                        entities[entity_type].append({
                            'text': match,
                            'start': text.find(match),
                            'end': text.find(match) + len(match),
                            'label': entity_type
                        })
        
        return entities
    
    def _transformer_extract(self, text: str, doc_type: str = 'general') -> Dict[str, List[Dict]]:
        """
        Extract entities using transformer-based NER model.
        
        Args:
            text (str): Document text
            doc_type (str): Document type for context
            
        Returns:
            Dict: Extracted entities
        """
        entities = {}
        
        # Only try to use transformer if ner_pipeline exists
        ner_pipeline = getattr(self, 'ner_pipeline', None)
        if ner_pipeline:
            try:
                # Get NER predictions
                ner_results = ner_pipeline(text)
                
                entities = {}
                for entity in ner_results:
                    entity_group = entity['entity_group']
                    if entity_group not in entities:
                        entities[entity_group] = []
                    entities[entity_group].append({
                        'text': entity['word'],
                        'start': entity['start'],
                        'end': entity['end'],
                        'label': entity_group,
                        'confidence': entity['score']
                    })
            except Exception as e:
                logger.error(f"Error in transformer extraction: {e}")
                # Continue with rule-based extraction
        
        # Custom extraction based on document type
        if doc_type in self.patterns:
            for entity_type, pattern in self.patterns[doc_type].items():
                matches = pattern.findall(text)
                if matches:
                    if entity_type not in entities:
                        entities[entity_type] = []
                    for match in matches:
                        # Handle tuple matches (capturing groups)
                        if isinstance(match, tuple):
                            match_text = match[0] if match and len(match) > 0 else ""
                        else:
                            match_text = match
                            
                        # Only add non-empty matches
                        if match_text:
                            entities[entity_type].append({
                                'text': match_text,
                                'start': text.find(match_text),
                                'end': text.find(match_text) + len(match_text),
                                'label': entity_type
                            })
        
        return entities
    
    def _rule_based_extract(self, text: str, doc_type: str = 'general') -> Dict[str, List[Dict]]:
        """
        Extract entities using rule-based patterns.
        
        Args:
            text (str): Document text
            doc_type (str): Document type for context
            
        Returns:
            Dict: Extracted entities
        """
        entities = {}
        
        # Apply patterns based on document type
        if doc_type in self.patterns:
            patterns_to_use = self.patterns[doc_type]
        else:
            # Use general patterns
            patterns_to_use = {}
            for doc_patterns in self.patterns.values():
                patterns_to_use.update(doc_patterns)
        
        for entity_type, pattern in patterns_to_use.items():
            matches = pattern.findall(text)
            if matches:
                entities[entity_type] = []
                for match in matches:
                    # Handle tuple matches (capturing groups)
                    if isinstance(match, tuple):
                        match_text = match[0] if match else ""
                    else:
                        match_text = match
                        
                    entities[entity_type].append({
                        'text': match_text,
                        'start': text.find(match_text),
                        'end': text.find(match_text) + len(match_text),
                        'label': entity_type
                    })
        
        return entities
    
    def extract_entities(self, text: str, doc_type: str = 'general') -> Dict[str, List[Dict]]:
        """
        Extract entities from document text.
        
        Args:
            text (str): Document text
            doc_type (str): Document type (invoice, resume, report)
            
        Returns:
            Dict: Extracted entities organized by entity type
        """
        if self.model_type == 'spacy' and hasattr(self, 'nlp'):
            return self._spacy_extract(text, doc_type)
        elif self.model_type == 'transformer' and getattr(self, 'ner_pipeline', None):
            return self._transformer_extract(text, doc_type)
        else:
            return self._rule_based_extract(text, doc_type)
    
    def extract_fields(self, text: str, doc_type: str = 'general') -> Dict[str, str]:
        """
        Extract key fields as a flat dictionary.
        
        Args:
            text (str): Document text
            doc_type (str): Document type
            
        Returns:
            Dict: Key-value pairs of extracted fields
        """
        entities = self.extract_entities(text, doc_type)
        fields = {}
        
        # Convert entities to flat fields
        for entity_type, entity_list in entities.items():
            if entity_list:
                # Take the first match for each field
                fields[entity_type] = entity_list[0]['text']
        
        return fields
    
    def _extract_invoice_fields(self, text: str) -> Dict[str, str]:
        """
        Extract fields specific to invoices.
        
        Args:
            text (str): Invoice text
            
        Returns:
            Dict[str, str]: Extracted invoice fields
        """
        fields = {}
        text_lower = text.lower()
        
        # Extract invoice number
        invoice_patterns = [
            r'invoice\s*(?:no\.?|number)\s*[:\-]?\s*([a-z0-9\-\/]+)',
            r'inv\s*(?:no\.?|number)\s*[:\-]?\s*([a-z0-9\-\/]+)',
            r'(?:invoice|inv)[\s\-#]*([a-z0-9\-\/]+)',
            r'#\s*([a-z0-9\-\/]+)'
        ]
        
        for pattern in invoice_patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                fields['invoice_number'] = match.group(1).strip()
                break
        
        # Extract vendor/issuer
        vendor_patterns = [
            r'(?:vendor|issuer|from)\s*[:\-]?\s*([a-z0-9\s\.,]+?)(?=\n|$)',
            r'([a-z0-9\s\.,]+?)\s*(?:invoice|bill)',
            r'^([a-z0-9\s\.,]+?)\s*\n'
        ]
        
        for pattern in vendor_patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE | re.MULTILINE)
            if match:
                vendor = match.group(1).strip()
                if len(vendor) > 3 and not vendor.isdigit():  # Filter out obvious non-names
                    fields['vendor'] = vendor.title()
                    break
        
        # Extract total amount
        amount_patterns = [
            r'(?:total|amount)\s*[:\-]?\s*[₹$€£¥]?\s*([0-9,]+\.?[0-9]*)',
            r'[₹$€£¥]\s*([0-9,]+\.?[0-9]*)',
            r'([0-9,]+\.?[0-9]*)\s*(?:inr|usd|eur|gbp|jpy)'
        ]
        
        for pattern in amount_patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                fields['total_amount'] = match.group(1).strip()
                break
        
        # Extract date
        date_patterns = [
            r'(?:date|dated)\s*[:\-]?\s*(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})',
            r'(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})'
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                fields['date'] = match.group(1).strip()
                break
        
        return fields

class DocumentSpecificExtractor:
    """
    Specialized extractors for specific document types.
    """
    
    @staticmethod
    def extract_invoice_fields(text: str) -> Dict[str, str]:
        """
        Extract fields specific to invoices.
        
        Args:
            text (str): Invoice text
            
        Returns:
            Dict: Extracted invoice fields
        """
        extractor = EntityExtractor(model_type='rule-based')
        return extractor.extract_fields(text, 'invoice')
    
    @staticmethod
    def extract_resume_fields(text: str) -> Dict[str, str]:
        """
        Extract fields specific to resumes.
        
        Args:
            text (str): Resume text
            
        Returns:
            Dict: Extracted resume fields
        """
        extractor = EntityExtractor(model_type='rule-based')
        return extractor.extract_fields(text, 'resume')
    
    @staticmethod
    def extract_report_fields(text: str) -> Dict[str, str]:
        """
        Extract fields specific to reports.
        
        Args:
            text (str): Report text
            
        Returns:
            Dict: Extracted report fields
        """
        extractor = EntityExtractor(model_type='rule-based')
        return extractor.extract_fields(text, 'report')

def main():
    """
    Example usage of the EntityExtractor
    """
    # Sample texts
    invoice_text = """
    ABC Solutions Pvt Ltd
    Invoice No: INV-2025-321
    Date: 15/03/2025
    Due Date: 30/03/2025
    
    Description          Quantity    Unit Price    Amount
    Software License     1           ₹50,000       ₹50,000
    Support Fee          1 year      ₹8,400        ₹8,400
    
    Subtotal: ₹58,400
    Tax: ₹0
    Total: ₹58,400
    """
    
    resume_text = """
    John Doe
    Email: john.doe@example.com
    Phone: (123) 456-7890
    
    Professional Experience:
    Software Engineer at XYZ Corp (2020-Present)
    
    Education:
    B.Tech in Computer Science, University of Technology (2016-2020)
    
    Skills:
    Python, Java, Machine Learning, NLP
    """
    
    report_text = """
    Q3 Sales Analysis Report
    Author: Jane Smith
    Date: October 15, 2025
    
    Executive Summary:
    This report analyzes Q3 sales data and provides recommendations.
    
    1. Sales Performance
    Q3 sales increased by 15% compared to Q2.
    
    2. Regional Analysis
    The Asia-Pacific region showed the highest growth.
    """
    
    # Initialize extractor
    extractor = EntityExtractor(model_type='rule-based')
    
    # Extract entities from different document types
    print("Invoice Entities:")
    invoice_entities = extractor.extract_entities(invoice_text, 'invoice')
    for entity_type, entities in invoice_entities.items():
        for entity in entities:
            print(f"  {entity_type}: {entity['text']}")
    
    print("\nResume Entities:")
    resume_entities = extractor.extract_entities(resume_text, 'resume')
    for entity_type, entities in resume_entities.items():
        for entity in entities:
            print(f"  {entity_type}: {entity['text']}")
    
    print("\nReport Entities:")
    report_entities = extractor.extract_entities(report_text, 'report')
    for entity_type, entities in report_entities.items():
        for entity in entities:
            print(f"  {entity_type}: {entity['text']}")

if __name__ == "__main__":
    main()