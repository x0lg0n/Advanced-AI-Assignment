"""
Document Classifier Module for Intelligent Document Understanding System

This module implements a document type classifier using transformer-based models
to identify document types such as invoices, resumes, and reports.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import numpy as np
import logging
from typing import List, Dict, Tuple, Union

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentTypeClassifier:
    """
    Classifies document types using transformer-based models or traditional ML approaches.
    """
    
    def __init__(self, model_type: str = 'transformer'):
        """
        Initialize the document classifier.
        
        Args:
            model_type (str): Type of model to use ('transformer' or 'traditional')
        """
        self.model_type = model_type
        self.classes = ['invoice', 'resume', 'report']
        self.class_labels = {cls: idx for idx, cls in enumerate(self.classes)}
        
        if model_type == 'transformer':
            self._init_transformer_model()
        else:
            self._init_traditional_model()
    
    def _init_transformer_model(self):
        """
        Initialize transformer-based model for document classification.
        """
        try:
            # Use a pre-trained model suitable for classification
            model_name = "distilbert-base-uncased"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            
            # Add classification head
            self.classifier = nn.Linear(self.model.config.hidden_size, len(self.classes))
            
            logger.info("Transformer model initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing transformer model: {e}")
            # Fallback to traditional model
            self.model_type = 'traditional'
            self._init_traditional_model()
    
    def _init_traditional_model(self):
        """
        Initialize traditional ML model (TF-IDF + Naive Bayes) for document classification.
        """
        try:
            self.pipeline = Pipeline([
                ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))),
                ('classifier', MultinomialNB())
            ])
            
            logger.info("Traditional model initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing traditional model: {e}")
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for classification.
        
        Args:
            text (str): Raw text
            
        Returns:
            str: Preprocessed text
        """
        # Simple preprocessing
        text = text.lower()
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text
    
    def _transformer_predict(self, texts: List[str]) -> Tuple[List[str], List[float]]:
        """
        Predict document types using transformer model.
        
        Args:
            texts (List[str]): List of document texts
            
        Returns:
            Tuple[List[str], List[float]]: Predicted classes and confidence scores
        """
        predictions = []
        confidences = []
        
        with torch.no_grad():
            for text in texts:
                try:
                    # Tokenize text
                    inputs = self.tokenizer(
                        text, 
                        return_tensors="pt", 
                        truncation=True, 
                        padding=True, 
                        max_length=512
                    )
                    
                    # Get model outputs
                    outputs = self.model(**inputs)
                    # Use CLS token embedding for classification
                    cls_embedding = outputs.last_hidden_state[:, 0, :]
                    
                    # Apply classification head
                    logits = self.classifier(cls_embedding)
                    probabilities = torch.softmax(logits, dim=1)
                    
                    # Get prediction
                    pred_idx = torch.argmax(probabilities, dim=1).item()
                    confidence = torch.max(probabilities).item()
                    
                    # Ensure pred_idx is within bounds
                    if 0 <= pred_idx < len(self.classes):
                        predictions.append(self.classes[pred_idx])  # type: ignore
                    else:
                        predictions.append('unknown')
                    confidences.append(float(confidence))
                except Exception as e:
                    logger.error(f"Error in transformer prediction: {e}")
                    predictions.append('unknown')
                    confidences.append(0.0)
        
        return predictions, confidences
    
    def _traditional_predict(self, texts: List[str]) -> Tuple[List[str], List[float]]:
        """
        Predict document types using traditional ML model.
        
        Args:
            texts (List[str]): List of document texts
            
        Returns:
            Tuple[List[str], List[float]]: Predicted classes and confidence scores
        """
        try:
            # Preprocess texts
            processed_texts = [self.preprocess_text(text) for text in texts]
            
            # Get predictions
            predictions = self.pipeline.predict(processed_texts)
            probabilities = self.pipeline.predict_proba(processed_texts)
            
            # Convert to class names and get max probabilities
            pred_classes = [self.classes[pred] for pred in predictions]
            confidences = [np.max(prob) for prob in probabilities]
            
            return pred_classes, confidences
        except Exception as e:
            logger.error(f"Error in traditional prediction: {e}")
            # Return default predictions
            return ['unknown'] * len(texts), [0.0] * len(texts)
    
    def train(self, texts: List[str], labels: List[str]):
        """
        Train the document classifier.
        
        Args:
            texts (List[str]): List of document texts
            labels (List[str]): List of document type labels
        """
        logger.info(f"Training {self.model_type} classifier with {len(texts)} samples")
        
        if self.model_type == 'transformer':
            logger.warning("Transformer model training not implemented in this example")
            # In a real implementation, you would implement training here
        else:
            # Train traditional model
            processed_texts = [self.preprocess_text(text) for text in texts]
            # Convert labels to indices
            label_indices = [self.class_labels.get(label, 0) for label in labels]
            
            self.pipeline.fit(processed_texts, label_indices)
            logger.info("Traditional model trained successfully")
    
    def predict(self, texts: List[str]) -> Tuple[List[str], List[float]]:
        """
        Predict document types for given texts.
        
        Args:
            texts (List[str]): List of document texts
            
        Returns:
            Tuple[List[str], List[float]]: Predicted classes and confidence scores
        """
        if not texts:
            return [], []
        
        if self.model_type == 'transformer':
            return self._transformer_predict(texts)
        else:
            return self._traditional_predict(texts)
    
    def predict_single(self, text: str) -> Tuple[str, float]:
        """
        Predict document type for a single text.
        
        Args:
            text (str): Document text
            
        Returns:
            Tuple[str, float]: Predicted class and confidence score
        """
        # First try keyword-based classification
        keyword_classifier = KeywordBasedClassifier()
        keyword_pred, keyword_conf = keyword_classifier.predict(text)
        
        # If keyword classification is confident enough, use it
        if keyword_conf > 0.3:
            return keyword_pred, keyword_conf
        
        # Otherwise, try ML classification
        predictions, confidences = self.predict([text])
        if predictions and confidences:
            return predictions[0], confidences[0]
        return 'unknown', 0.0

class KeywordBasedClassifier:
    """
    Simple keyword-based classifier as a fallback or for initial classification.
    """
    
    def __init__(self):
        """
        Initialize keyword-based classifier with domain-specific keywords.
        """
        self.keywords = {
            'invoice': [
                'invoice', 'bill', 'total', 'amount', 'due date', 'payment', 
                'tax', 'subtotal', 'balance', 'receipt', 'purchase order'
            ],
            'resume': [
                'experience', 'education', 'skills', 'contact', 'objective',
                'employment', 'qualification', 'certification', 'references',
                'work history', 'professional summary'
            ],
            'report': [
                'analysis', 'findings', 'conclusion', 'recommendation',
                'executive summary', 'data', 'statistics', 'methodology',
                'results', 'discussion', 'introduction', 'abstract'
            ]
        }
    
    def predict(self, text: str) -> Tuple[str, float]:
        """
        Predict document type based on keyword matching.
        
        Args:
            text (str): Document text
            
        Returns:
            Tuple[str, float]: Predicted class and confidence score
        """
        text_lower = text.lower()
        scores = {}
        
        for doc_type, keywords in self.keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 1
            scores[doc_type] = score
        
        # Find the document type with the highest score
        if scores:
            max_score = max(scores.values())
            # Even with a low score, we should try to classify if there's any match
            if max_score > 0:
                predicted_type = max(scores, key=lambda x: scores[x])
                # Normalize confidence to be between 0 and 1
                confidence = min(scores[predicted_type] / len(self.keywords[predicted_type]), 1.0)
                return predicted_type, confidence
            else:
                # If no keywords match, let's try a more lenient approach
                # Check for common document indicators
                resume_indicators = ['experience', 'education', 'skills', 'contact', 'email', 'phone', 'address']
                invoice_indicators = ['invoice', 'bill', 'total', 'amount', 'due date', 'payment', 'tax']
                report_indicators = ['report', 'analysis', 'summary', 'findings', 'conclusion']
                
                resume_score = sum(1 for indicator in resume_indicators if indicator in text_lower)
                invoice_score = sum(1 for indicator in invoice_indicators if indicator in text_lower)
                report_score = sum(1 for indicator in report_indicators if indicator in text_lower)
                
                # Return the document type with the highest indicator score
                if resume_score > 0 or invoice_score > 0 or report_score > 0:
                    scores = {'resume': resume_score, 'invoice': invoice_score, 'report': report_score}
                    predicted_type = max(scores, key=lambda x: scores[x])
                    confidence = min(scores[predicted_type] / 3.0, 1.0)  # Normalize by max possible score
                    return predicted_type, confidence
        
        return 'unknown', 0.0

def main():
    """
    Example usage of the DocumentTypeClassifier
    """
    # Example texts
    sample_texts = [
        "Invoice No: INV-2025-321, Total Amount: ₹58,400, Vendor: ABC Solutions Pvt Ltd",
        "Experience: Software Engineer at XYZ Corp. Education: B.Tech in Computer Science",
        "Executive Summary: This report analyzes Q3 sales data and provides recommendations"
    ]
    
    # Initialize classifiers
    transformer_classifier = DocumentTypeClassifier(model_type='transformer')
    traditional_classifier = DocumentTypeClassifier(model_type='traditional')
    keyword_classifier = KeywordBasedClassifier()
    
    # Test keyword-based classifier
    print("Keyword-based Classification:")
    for i, text in enumerate(sample_texts):
        pred_type, confidence = keyword_classifier.predict(text)
        print(f"Text {i+1}: {pred_type} (confidence: {confidence:.2f})")
    
    # Note: Training and prediction with ML models would require actual training data
    # which is not included in this example

if __name__ == "__main__":
    main()