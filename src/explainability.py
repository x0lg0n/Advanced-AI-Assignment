"""
Explainability Module for Intelligent Document Understanding System

This module provides explainable AI capabilities including attention visualization
and LIME explanations for model predictions.
"""

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from lime import lime_image
from lime.wrappers.scikit_image import SegmentationAlgorithm
from typing import List, Dict, Tuple, Any
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AttentionVisualizer:
    """
    Visualizes attention weights from transformer models as heatmaps overlaid on documents.
    """
    
    def __init__(self):
        """
        Initialize the attention visualizer.
        """
        pass
    
    def generate_attention_heatmap(self, 
                                 image: np.ndarray, 
                                 attention_weights: torch.Tensor,
                                 bbox: List[List[int]],
                                 alpha: float = 0.4) -> np.ndarray:
        """
        Generate attention heatmap overlaid on document image.
        
        Args:
            image: Document image as numpy array
            attention_weights: Attention weights from model
            bbox: Bounding boxes for tokens
            alpha: Transparency of heatmap overlay
            
        Returns:
            Image with attention heatmap overlay
        """
        # Create attention map based on bounding boxes
        h, w = image.shape[:2]
        attention_map = np.zeros((h, w), dtype=np.float32)
        
        # Normalize attention weights
        attention_weights = torch.softmax(attention_weights, dim=0)
        attention_values = attention_weights.cpu().numpy()
        
        # Map attention weights to bounding box regions
        for i, box in enumerate(bbox):
            if i < len(attention_values):
                # Convert box coordinates to integers
                x_min, y_min, x_max, y_max = [int(coord) for coord in box]
                
                # Ensure coordinates are within image bounds
                x_min = max(0, x_min)
                y_min = max(0, y_min)
                x_max = min(w, x_max)
                y_max = min(h, y_max)
                
                # Apply attention weight to region
                attention_map[y_min:y_max, x_min:x_max] = max(
                    attention_map[y_min:y_max, x_min:x_max], 
                    attention_values[i]
                )
        
        # Normalize attention map
        if attention_map.max() > 0:
            attention_map = attention_map / attention_map.max()
        
        # Apply colormap
        heatmap = cv2.applyColorMap(
            np.uint8(255 * attention_map), 
            cv2.COLORMAP_JET
        )
        
        # Overlay heatmap on original image
        overlay = cv2.addWeighted(image, 1-alpha, heatmap, alpha, 0)
        
        return overlay
    
    def visualize_token_attention(self,
                                image: np.ndarray,
                                tokens: List[str],
                                attention_weights: torch.Tensor,
                                bbox: List[List[int]]) -> Dict[str, Any]:
        """
        Create visualization of token-level attention.
        
        Args:
            image: Document image
            tokens: List of tokens
            attention_weights: Attention weights
            bbox: Bounding boxes for tokens
            
        Returns:
            Dictionary with visualization data
        """
        # Generate heatmap
        heatmap_image = self.generate_attention_heatmap(image, attention_weights, bbox)
        
        # Get top attended tokens
        attention_weights = torch.softmax(attention_weights, dim=0)
        top_indices = torch.argsort(attention_weights, descending=True)[:5]
        
        top_tokens = []
        for idx in top_indices:
            if idx < len(tokens):
                top_tokens.append({
                    'token': tokens[idx],
                    'attention_weight': attention_weights[idx].item(),
                    'bbox': bbox[idx] if idx < len(bbox) else None
                })
        
        return {
            'heatmap_image': heatmap_image,
            'top_tokens': top_tokens
        }

class LIMEExplainer:
    """
    LIME explainer for document understanding models.
    """
    
    def __init__(self, model_predict_fn, num_samples: int = 1000):
        """
        Initialize LIME explainer.
        
        Args:
            model_predict_fn: Function that takes image segments and returns predictions
            num_samples: Number of samples to generate for LIME
        """
        self.model_predict_fn = model_predict_fn
        self.num_samples = num_samples
        
        # Initialize LIME explainer
        self.explainer = lime_image.LimeImageExplainer(
            feature_selection='auto',
            random_state=42
        )
        
        # Segmentation algorithm
        self.segmenter = SegmentationAlgorithm(
            algo_type='quickshift',
            kernel_size=4,
            max_dist=200,
            ratio=0.2,
            random_seed=42
        )
    
    def explain_prediction(self, 
                          image: np.ndarray,
                          labels: List[int] = None,
                          top_labels: int = 3) -> Any:
        """
        Generate LIME explanation for model prediction.
        
        Args:
            image: Input document image
            labels: Labels to explain (None for all labels)
            top_labels: Number of top labels to explain
            
        Returns:
            LIME explanation object
        """
        try:
            explanation = self.explainer.explain_instance(
                image,
                self.model_predict_fn,
                labels=labels,
                top_labels=top_labels,
                num_samples=self.num_samples,
                segmentation_fn=self.segmenter
            )
            
            return explanation
        except Exception as e:
            logger.error(f"Error generating LIME explanation: {e}")
            return None
    
    def visualize_explanation(self, 
                            explanation: Any,
                            label: int = 0,
                            num_features: int = 10) -> np.ndarray:
        """
        Visualize LIME explanation as an image overlay.
        
        Args:
            explanation: LIME explanation object
            label: Label to visualize
            num_features: Number of features to show
            
        Returns:
            Explanation visualization image
        """
        if explanation is None:
            return None
            
        try:
            # Get explanation image
            temp, mask = explanation.get_image_and_mask(
                label,
                positive_only=False,
                num_features=num_features,
                hide_rest=False
            )
            
            return temp
        except Exception as e:
            logger.error(f"Error visualizing LIME explanation: {e}")
            return None

class ModelInterpreter:
    """
    Comprehensive model interpreter combining attention visualization and LIME.
    """
    
    def __init__(self, model):
        """
        Initialize model interpreter.
        
        Args:
            model: Trained document understanding model
        """
        self.model = model
        self.attention_visualizer = AttentionVisualizer()
        
        # Create prediction function for LIME
        def predict_fn(images):
            # Convert images to tensor
            if isinstance(images, np.ndarray):
                images = torch.tensor(images).float()
            elif not isinstance(images, torch.Tensor):
                images = torch.stack([torch.tensor(img).float() for img in images])
            
            # Add batch dimension if needed
            if len(images.shape) == 3:
                images = images.unsqueeze(0)
            
            # Move to device if model is on GPU
            if next(self.model.parameters()).is_cuda:
                images = images.cuda()
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(pixel_values=images.permute(0, 3, 1, 2))
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
                probabilities = torch.softmax(logits, dim=1)
                
            return probabilities.cpu().numpy()
        
        self.lime_explainer = LIMEExplainer(predict_fn)
    
    def generate_explanation(self, 
                           image: np.ndarray,
                           input_ids: torch.Tensor = None,
                           bbox: List[List[int]] = None,
                           attention_weights: torch.Tensor = None) -> Dict[str, Any]:
        """
        Generate comprehensive explanation for model prediction.
        
        Args:
            image: Document image
            input_ids: Token IDs (for attention visualization)
            bbox: Bounding boxes (for attention visualization)
            attention_weights: Attention weights (for attention visualization)
            
        Returns:
            Dictionary with explanation visualizations
        """
        explanations = {}
        
        # Generate LIME explanation
        lime_explanation = self.lime_explainer.explain_prediction(image)
        if lime_explanation:
            lime_vis = self.lime_explainer.visualize_explanation(lime_explanation)
            if lime_vis is not None:
                explanations['lime_explanation'] = lime_vis
        
        # Generate attention visualization if available
        if attention_weights is not None and bbox is not None:
            # Dummy tokens for visualization
            tokens = [f"token_{i}" for i in range(len(bbox))]
            attention_vis = self.attention_visualizer.visualize_token_attention(
                image, tokens, attention_weights, bbox
            )
            explanations['attention_visualization'] = attention_vis
        
        return explanations
    
    def save_explanation(self, 
                        explanations: Dict[str, Any], 
                        output_path: str) -> bool:
        """
        Save explanation visualizations to files.
        
        Args:
            explanations: Dictionary with explanation visualizations
            output_path: Base path for saving files
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Save LIME explanation
            if 'lime_explanation' in explanations:
                lime_path = f"{output_path}_lime.png"
                cv2.imwrite(lime_path, explanations['lime_explanation'])
                logger.info(f"LIME explanation saved to {lime_path}")
            
            # Save attention visualization
            if 'attention_visualization' in explanations:
                attention_data = explanations['attention_visualization']
                if 'heatmap_image' in attention_data:
                    heatmap_path = f"{output_path}_attention.png"
                    cv2.imwrite(heatmap_path, attention_data['heatmap_image'])
                    logger.info(f"Attention heatmap saved to {heatmap_path}")
                
                # Save top tokens info
                if 'top_tokens' in attention_data:
                    top_tokens_path = f"{output_path}_top_tokens.txt"
                    with open(top_tokens_path, 'w') as f:
                        for token_info in attention_data['top_tokens']:
                            f.write(f"{token_info['token']}: {token_info['attention_weight']:.4f}\n")
                    logger.info(f"Top tokens saved to {top_tokens_path}")
            
            return True
        except Exception as e:
            logger.error(f"Error saving explanations: {e}")
            return False

def main():
    """
    Example usage of the explainability module
    """
    # Initialize components
    attention_vis = AttentionVisualizer()
    logger.info("Attention visualizer initialized")
    
    # Example usage would require actual model and data
    logger.info("Explainability module ready for use")

if __name__ == "__main__":
    main()