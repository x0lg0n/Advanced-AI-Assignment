"""
Reasoning Engine for Intelligent Document Understanding System

This module implements rule-based and neural reasoning for automated decision-making
based on extracted document information.
"""

import re
from typing import Dict, List, Tuple, Any, Union
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentReasoningEngine:
    """
    Reasoning engine for making decisions based on extracted document information.
    """
    
    def __init__(self):
        """
        Initialize the reasoning engine with rule sets for different document types.
        """
        self.rules = self._define_rules()
    
    def _define_rules(self) -> Dict[str, Dict[str, Any]]:
        """
        Define rule sets for different document types.
        
        Returns:
            Dictionary of rules organized by document type
        """
        return {
            'invoice': {
                'validation_rules': [
                    self._validate_invoice_totals,
                    self._check_missing_fields,
                    self._verify_vendor_information
                ],
                'anomaly_detection_rules': [
                    self._detect_unusual_amounts,
                    self._check_date_consistency
                ]
            },
            'resume': {
                'ranking_rules': [
                    self._rank_experience,
                    self._rank_education,
                    self._rank_skills
                ],
                'validation_rules': [
                    self._check_resume_completeness
                ]
            },
            'report': {
                'analysis_rules': [
                    self._extract_key_findings,
                    self._identify_recommendations
                ],
                'validation_rules': [
                    self._check_report_structure
                ]
            }
        }
    
    def _validate_invoice_totals(self, fields: Dict[str, str]) -> Tuple[bool, str]:
        """
        Validate that invoice totals are consistent.
        
        Args:
            fields: Extracted invoice fields
            
        Returns:
            Tuple of validation result and message
        """
        try:
            # Extract amount fields
            subtotal = self._parse_currency(fields.get('subtotal', '0'))
            tax = self._parse_currency(fields.get('tax', '0'))
            total = self._parse_currency(fields.get('total_amount', '0'))
            
            # Calculate expected total
            expected_total = subtotal + tax
            
            # Check if calculated total matches stated total
            if abs(expected_total - total) < 0.01:  # Allow for small rounding differences
                return True, "Invoice totals are consistent"
            else:
                return False, f"Total mismatch: calculated {expected_total}, stated {total}"
        except Exception as e:
            return False, f"Error validating totals: {e}"
    
    def _check_missing_fields(self, fields: Dict[str, str]) -> Tuple[bool, str]:
        """
        Check for missing required fields in invoice.
        
        Args:
            fields: Extracted invoice fields
            
        Returns:
            Tuple of validation result and message
        """
        required_fields = ['invoice_number', 'vendor', 'total_amount', 'date']
        missing_fields = [field for field in required_fields if field not in fields or not fields[field]]
        
        if missing_fields:
            return False, f"Missing required fields: {', '.join(missing_fields)}"
        else:
            return True, "All required fields present"
    
    def _verify_vendor_information(self, fields: Dict[str, str]) -> Tuple[bool, str]:
        """
        Verify vendor information format.
        
        Args:
            fields: Extracted invoice fields
            
        Returns:
            Tuple of validation result and message
        """
        vendor = fields.get('vendor', '')
        if not vendor:
            return False, "Vendor information missing"
        
        # Check if vendor name looks reasonable (contains at least two words)
        if len(vendor.split()) < 2:
            return False, "Vendor name appears incomplete"
        
        return True, "Vendor information format valid"
    
    def _detect_unusual_amounts(self, fields: Dict[str, str]) -> Tuple[bool, str]:
        """
        Detect unusually high or low amounts.
        
        Args:
            fields: Extracted invoice fields
            
        Returns:
            Tuple of detection result and message
        """
        try:
            total = self._parse_currency(fields.get('total_amount', '0'))
            
            # Simple heuristic: flag amounts over 100,000 as potentially unusual
            if total > 100000:
                return True, f"Unusually high amount detected: {total}"
            elif total < 0:
                return True, f"Negative amount detected: {total}"
            else:
                return False, "Amount appears normal"
        except Exception as e:
            return False, f"Error analyzing amounts: {e}"
    
    def _check_date_consistency(self, fields: Dict[str, str]) -> Tuple[bool, str]:
        """
        Check consistency between invoice date and due date.
        
        Args:
            fields: Extracted invoice fields
            
        Returns:
            Tuple of validation result and message
        """
        invoice_date = fields.get('date', '')
        due_date = fields.get('due_date', '')
        
        if not invoice_date or not due_date:
            return False, "Missing date information for consistency check"
        
        # Simple check: due date should be after invoice date
        # In a real implementation, you would parse dates properly
        if due_date >= invoice_date:
            return True, "Date consistency check passed"
        else:
            return False, "Due date is before invoice date"
    
    def _rank_experience(self, fields: Dict[str, str]) -> Tuple[float, str]:
        """
        Rank candidate based on experience.
        
        Args:
            fields: Extracted resume fields
            
        Returns:
            Tuple of ranking score and message
        """
        experience_text = fields.get('experience', '')
        if not experience_text:
            return 0.0, "No experience information found"
        
        # Simple keyword-based scoring
        years_pattern = re.compile(r'(\d+)\s*(?:years?|yrs?)', re.IGNORECASE)
        years_matches = years_pattern.findall(experience_text)
        
        if years_matches:
            total_years = sum(int(year) for year in years_matches)
            # Normalize score (assuming 20 years is maximum)
            score = min(total_years / 20.0, 1.0)
            return score, f"Total experience: {total_years} years"
        else:
            # Look for other experience indicators
            experience_indicators = ['senior', 'lead', 'manager', 'director']
            score = sum(0.1 for word in experience_indicators if word in experience_text.lower())
            return min(score, 1.0), "Experience scored based on keywords"
    
    def _rank_education(self, fields: Dict[str, str]) -> Tuple[float, str]:
        """
        Rank candidate based on education.
        
        Args:
            fields: Extracted resume fields
            
        Returns:
            Tuple of ranking score and message
        """
        education_text = fields.get('education', '') or fields.get('degree', '')
        if not education_text:
            return 0.0, "No education information found"
        
        # Degree ranking (higher degrees get higher scores)
        degree_scores = {
            'phd': 1.0,
            'doctorate': 1.0,
            'master': 0.8,
            'ms': 0.8,
            'mba': 0.8,
            'bachelor': 0.6,
            'bs': 0.6,
            'btch': 0.6
        }
        
        education_lower = education_text.lower()
        for degree, score in degree_scores.items():
            if degree in education_lower:
                return score, f"Education level: {degree}"
        
        return 0.2, "Education information present but level unclear"
    
    def _rank_skills(self, fields: Dict[str, str]) -> Tuple[float, str]:
        """
        Rank candidate based on skills.
        
        Args:
            fields: Extracted resume fields
            
        Returns:
            Tuple of ranking score and message
        """
        skills_text = fields.get('skills', '') or fields.get('skill', '')
        if not skills_text:
            return 0.0, "No skills information found"
        
        # Count skills (assuming comma or semicolon separated)
        skill_count = len(re.split(r'[;,]', skills_text))
        
        # Normalize score (assuming 20 skills is maximum)
        score = min(skill_count / 20.0, 1.0)
        return score, f"Number of skills: {skill_count}"
    
    def _check_resume_completeness(self, fields: Dict[str, str]) -> Tuple[bool, str]:
        """
        Check if resume has essential sections.
        
        Args:
            fields: Extracted resume fields
            
        Returns:
            Tuple of validation result and message
        """
        essential_fields = ['name', 'email', 'experience', 'education']
        missing_fields = [field for field in essential_fields if field not in fields or not fields[field]]
        
        if missing_fields:
            return False, f"Missing essential sections: {', '.join(missing_fields)}"
        else:
            return True, "Resume has all essential sections"
    
    def _extract_key_findings(self, fields: Dict[str, str]) -> Tuple[List[str], str]:
        """
        Extract key findings from report.
        
        Args:
            fields: Extracted report fields
            
        Returns:
            Tuple of key findings and message
        """
        report_text = fields.get('raw_text', '')
        if not report_text:
            return [], "No report text available"
        
        # Simple extraction of sentences containing key words
        key_words = ['findings', 'results', 'discovered', 'identified', 'concluded']
        sentences = re.split(r'[.!?]+', report_text)
        
        key_findings = []
        for sentence in sentences:
            sentence_clean = sentence.strip()
            if any(word in sentence_clean.lower() for word in key_words) and len(sentence_clean) > 20:
                key_findings.append(sentence_clean)
        
        return key_findings[:5], f"Extracted {len(key_findings)} key findings"
    
    def _identify_recommendations(self, fields: Dict[str, str]) -> Tuple[List[str], str]:
        """
        Identify recommendations in report.
        
        Args:
            fields: Extracted report fields
            
        Returns:
            Tuple of recommendations and message
        """
        report_text = fields.get('raw_text', '')
        if not report_text:
            return [], "No report text available"
        
        # Extract sentences containing recommendation keywords
        rec_words = ['recommend', 'suggest', 'should', 'ought to', 'advised']
        sentences = re.split(r'[.!?]+', report_text)
        
        recommendations = []
        for sentence in sentences:
            sentence_clean = sentence.strip()
            if any(word in sentence_clean.lower() for word in rec_words) and len(sentence_clean) > 20:
                recommendations.append(sentence_clean)
        
        return recommendations[:5], f"Identified {len(recommendations)} recommendations"
    
    def _check_report_structure(self, fields: Dict[str, str]) -> Tuple[bool, str]:
        """
        Check if report has proper structure.
        
        Args:
            fields: Extracted report fields
            
        Returns:
            Tuple of validation result and message
        """
        required_sections = ['title', 'introduction', 'conclusion']
        missing_sections = [section for section in required_sections if section not in fields or not fields[section]]
        
        if missing_sections:
            return False, f"Missing required sections: {', '.join(missing_sections)}"
        else:
            return True, "Report has required sections"
    
    def _parse_currency(self, amount_str: str) -> float:
        """
        Parse currency string to float.
        
        Args:
            amount_str: Currency string
            
        Returns:
            Parsed amount as float
        """
        if not amount_str:
            return 0.0
        
        # Remove currency symbols and commas
        cleaned = re.sub(r'[₹$€£,]', '', amount_str)
        try:
            return float(cleaned)
        except ValueError:
            return 0.0
    
    def validate_document(self, doc_type: str, fields: Dict[str, str]) -> Dict[str, Any]:
        """
        Validate document based on its type.
        
        Args:
            doc_type: Type of document (invoice, resume, report)
            fields: Extracted fields from document
            
        Returns:
            Dictionary with validation results
        """
        results = {
            'document_type': doc_type,
            'validations': [],
            'overall_valid': True
        }
        
        # Apply validation rules for document type
        if doc_type in self.rules and 'validation_rules' in self.rules[doc_type]:
            for rule_fn in self.rules[doc_type]['validation_rules']:
                try:
                    is_valid, message = rule_fn(fields)
                    results['validations'].append({
                        'rule': rule_fn.__name__,
                        'valid': is_valid,
                        'message': message
                    })
                    
                    if not is_valid:
                        results['overall_valid'] = False
                except Exception as e:
                    results['validations'].append({
                        'rule': rule_fn.__name__,
                        'valid': False,
                        'message': f"Error applying rule: {e}"
                    })
                    results['overall_valid'] = False
        
        return results
    
    def analyze_document(self, doc_type: str, fields: Dict[str, str]) -> Dict[str, Any]:
        """
        Analyze document and provide insights.
        
        Args:
            doc_type: Type of document (invoice, resume, report)
            fields: Extracted fields from document
            
        Returns:
            Dictionary with analysis results
        """
        results = {
            'document_type': doc_type,
            'analysis': []
        }
        
        if doc_type == 'invoice':
            # Apply anomaly detection rules
            if 'anomaly_detection_rules' in self.rules[doc_type]:
                for rule_fn in self.rules[doc_type]['anomaly_detection_rules']:
                    try:
                        detected, message = rule_fn(fields)
                        results['analysis'].append({
                            'type': 'anomaly_detection',
                            'rule': rule_fn.__name__,
                            'detected': detected,
                            'message': message
                        })
                    except Exception as e:
                        results['analysis'].append({
                            'type': 'anomaly_detection',
                            'rule': rule_fn.__name__,
                            'detected': False,
                            'message': f"Error applying rule: {e}"
                        })
        
        elif doc_type == 'resume':
            # Apply ranking rules
            total_score = 0.0
            score_count = 0
            
            if 'ranking_rules' in self.rules[doc_type]:
                for rule_fn in self.rules[doc_type]['ranking_rules']:
                    try:
                        score, message = rule_fn(fields)
                        results['analysis'].append({
                            'type': 'ranking',
                            'rule': rule_fn.__name__,
                            'score': score,
                            'message': message
                        })
                        total_score += score
                        score_count += 1
                    except Exception as e:
                        results['analysis'].append({
                            'type': 'ranking',
                            'rule': rule_fn.__name__,
                            'score': 0.0,
                            'message': f"Error applying rule: {e}"
                        })
            
            # Calculate overall ranking score
            if score_count > 0:
                overall_score = total_score / score_count
                results['overall_ranking_score'] = overall_score
        
        elif doc_type == 'report':
            # Apply analysis rules
            if 'analysis_rules' in self.rules[doc_type]:
                for rule_fn in self.rules[doc_type]['analysis_rules']:
                    try:
                        findings, message = rule_fn(fields)
                        results['analysis'].append({
                            'type': 'content_analysis',
                            'rule': rule_fn.__name__,
                            'findings': findings,
                            'message': message
                        })
                    except Exception as e:
                        results['analysis'].append({
                            'type': 'content_analysis',
                            'rule': rule_fn.__name__,
                            'findings': [],
                            'message': f"Error applying rule: {e}"
                        })
        
        return results
    
    def make_decision(self, doc_type: str, fields: Dict[str, str]) -> Dict[str, Any]:
        """
        Make decision based on document analysis.
        
        Args:
            doc_type: Type of document
            fields: Extracted fields from document
            
        Returns:
            Dictionary with decision and confidence
        """
        # Validate document first
        validation_results = self.validate_document(doc_type, fields)
        
        decision = {
            'document_type': doc_type,
            'validation_results': validation_results,
            'decision': 'unknown',
            'confidence': 0.0,
            'reasoning': []
        }
        
        if doc_type == 'invoice':
            # For invoices, decision is based on validation
            if validation_results['overall_valid']:
                decision['decision'] = 'Valid'
                decision['confidence'] = 0.9
                decision['reasoning'].append("All validation checks passed")
            else:
                decision['decision'] = 'Invalid'
                decision['confidence'] = 0.8
                invalid_checks = [v for v in validation_results['validations'] if not v['valid']]
                decision['reasoning'].append(f"Failed checks: {len(invalid_checks)}")
        
        elif doc_type == 'resume':
            # For resumes, decision is based on ranking
            analysis_results = self.analyze_document(doc_type, fields)
            ranking_score = analysis_results.get('overall_ranking_score', 0.0)
            
            decision['decision'] = 'Ranking'
            decision['confidence'] = min(ranking_score + 0.1, 1.0)  # Boost confidence slightly
            decision['ranking_score'] = ranking_score
            decision['reasoning'].append(f"Candidate ranking score: {ranking_score:.2f}")
        
        elif doc_type == 'report':
            # For reports, decision is based on content completeness
            decision['decision'] = 'Analyzed'
            decision['confidence'] = 0.85
            decision['reasoning'].append("Report content analyzed successfully")
        
        return decision

def main():
    """
    Example usage of the DocumentReasoningEngine
    """
    # Initialize reasoning engine
    engine = DocumentReasoningEngine()
    
    # Example invoice validation
    invoice_fields = {
        'invoice_number': 'INV-2025-321',
        'vendor': 'ABC Solutions Pvt Ltd',
        'subtotal': '₹50,000',
        'tax': '₹8,400',
        'total_amount': '₹58,400',
        'date': '15/03/2025',
        'due_date': '30/03/2025'
    }
    
    decision = engine.make_decision('invoice', invoice_fields)
    logger.info(f"Invoice decision: {decision}")

if __name__ == "__main__":
    main()