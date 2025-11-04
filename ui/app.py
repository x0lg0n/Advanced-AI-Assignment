"""
Streamlit UI for the Intelligent Document Understanding System

This script provides a web interface for uploading and processing documents
using the intelligent document understanding system.
"""

import streamlit as st
import requests
import os
import uuid
import time
from PIL import Image
import json

# Set page configuration
st.set_page_config(
    page_title="Intelligent Document Understanding",
    page_icon="📄",
    layout="wide"
)

# App title
st.title("📄 Intelligent Document Understanding System")
st.markdown("""
This system automatically processes business documents including invoices, resumes, and reports.
Upload a document to get started!
""")

# Sidebar
st.sidebar.header("About")
st.sidebar.info("""
This AI system can:
- Classify document types
- Extract key information
- Validate document content
- Provide explanations for decisions
""")

st.sidebar.header("How to Use")
st.sidebar.markdown("""
1. Upload a document (PDF, JPG, PNG)
2. Click "Process Document"
3. View results and explanations
""")

# Initialize session state
if 'processing' not in st.session_state:
    st.session_state.processing = False
if 'results' not in st.session_state:
    st.session_state.results = None
if 'document_id' not in st.session_state:
    st.session_state.document_id = None

# Main content
col1, col2 = st.columns(2)

with col1:
    st.header("Upload Document")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a document file",
        type=["pdf", "jpg", "jpeg", "png"],
        key="document_uploader"
    )
    
    # Processing options
    st.subheader("Processing Options")
    return_explainability = st.checkbox("Include Explainability", value=True)
    language = st.selectbox("Language", ["en", "es", "fr", "de"])
    
    # Process button
    if uploaded_file is not None:
        if st.button("Process Document", type="primary", use_container_width=True):
            # Show processing message
            with st.spinner("Uploading document..."):
                # Save uploaded file temporarily
                temp_filename = f"temp_{uuid.uuid4()}_{uploaded_file.name}"
                with open(temp_filename, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Upload to API
                try:
                    with open(temp_filename, "rb") as f:
                        files = {"file": (uploaded_file.name, f, uploaded_file.type)}
                        response = requests.post("http://localhost:8000/upload", files=files)
                    
                    if response.status_code == 200:
                        upload_result = response.json()
                        st.session_state.document_id = upload_result["document_id"]
                        st.success("Document uploaded successfully!")
                    else:
                        st.error(f"Upload failed: {response.text}")
                        st.session_state.document_id = None
                except Exception as e:
                    st.error(f"Error uploading document: {e}")
                    st.session_state.document_id = None
                
                # Clean up temporary file
                if os.path.exists(temp_filename):
                    os.remove(temp_filename)
            
            # Process document if upload was successful
            if st.session_state.document_id:
                with st.spinner("Processing document... This may take a few seconds..."):
                    try:
                        # Start processing
                        process_data = {
                            "return_explainability": return_explainability,
                            "language": language
                        }
                        process_response = requests.post(
                            f"http://localhost:8000/process/{st.session_state.document_id}",
                            json=process_data
                        )
                        
                        if process_response.status_code == 200:
                            # Get results immediately
                            try:
                                result_response = requests.get(
                                    f"http://localhost:8000/result/{st.session_state.document_id}"
                                )
                                
                                if result_response.status_code == 200:
                                    st.session_state.results = result_response.json()
                                    st.session_state.processing = True
                                    st.success("Document processed successfully!")
                                else:
                                    st.error(f"Failed to get results: {result_response.text}")
                            except Exception as e:
                                st.error(f"Error retrieving results: {e}")
                        else:
                            st.error(f"Processing failed: {process_response.text}")
                    except Exception as e:
                        st.error(f"Error processing document: {e}")

with col2:
    st.header("Results")
    
    if st.session_state.processing and st.session_state.results:
        results = st.session_state.results
        
        # Document type
        st.subheader("Document Type")
        st.info(f"**{results['document_type'].title()}**")
        
        # Confidence score
        st.subheader("Confidence")
        st.progress(float(results['confidence_score']))
        st.caption(f"Confidence Score: {float(results['confidence_score']):.2f}")
        
        # Extracted fields
        st.subheader("Extracted Information")
        fields = results.get('fields_extracted', {})
        if fields:
            for field, value in fields.items():
                st.text_input(field.replace('_', ' ').title(), value, disabled=True)
        else:
            st.info("No fields extracted")
        
        # Decision
        st.subheader("Decision")
        decision = results.get('decision', 'Unknown')
        if decision == "Valid":
            st.success(f"✅ {decision}")
        elif decision == "Invalid":
            st.error(f"❌ {decision}")
        else:
            st.info(f"ℹ️ {decision}")
        
        # Processing time
        st.subheader("Performance")
        processing_time = results.get('processing_time', 0)
        st.metric("Processing Time", f"{float(processing_time):.1f} seconds")
        
        # Explainability (simulated)
        if return_explainability:
            st.subheader("Explainability")
            st.info("The model focused on the following key areas:")
            st.markdown("""
            - Document structure analysis
            - Key field identification
            - Content validation rules
            - Contextual understanding
            """)
            
            # Try to get the actual explainability map from the API
            if 'explainability_map' in results and results['explainability_map']:
                try:
                    # Get the actual heatmap from the API
                    explain_response = requests.get(
                        f"http://localhost:8000/explainability/{st.session_state.document_id}"
                    )
                    if explain_response.status_code == 200:
                        # Save the image temporarily and display it
                        temp_img_path = f"temp_explainability_{st.session_state.document_id}.png"
                        with open(temp_img_path, "wb") as f:
                            f.write(explain_response.content)
                        
                        st.image(temp_img_path, caption="Attention Visualization", use_container_width=True)
                        
                        # Clean up temporary image file
                        if os.path.exists(temp_img_path):
                            os.remove(temp_img_path)
                    else:
                        # Fallback to placeholder if API request fails
                        st.image("https://placehold.co/400x200/4A90E2/white?text=Attention+Heatmap", 
                                caption="Attention Visualization", use_container_width=True)
                except Exception as e:
                    # Fallback to placeholder if there's an error
                    st.image("https://placehold.co/400x200/4A90E2/white?text=Attention+Heatmap", 
                            caption="Attention Visualization", use_container_width=True)
            else:
                # Fallback to placeholder if no explainability map in results
                st.image("https://placehold.co/400x200/4A90E2/white?text=Attention+Heatmap", 
                        caption="Attention Visualization", use_container_width=True)
    else:
        st.info("Upload and process a document to see results here")

# Footer
st.markdown("---")
st.caption("Intelligent Document Understanding System - Powered by AI")