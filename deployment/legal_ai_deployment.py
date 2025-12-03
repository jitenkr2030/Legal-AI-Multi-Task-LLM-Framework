"""
Legal AI Deployment and Inference System
Author: MiniMax Agent
Version: 1.0.0

Production-ready deployment system for Legal AI models with REST API,
real-time inference, and multi-specialization support.
"""

import os
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple, Union, Any
import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import asyncio
import json
import logging
from pathlib import Path
import time
from datetime import datetime
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from legal_ai_llm.models.architectures.base_architecture import create_legal_ai_model
from legal_ai_llm.data.preprocessing import PreprocessingConfig
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

# FastAPI app initialization
app = FastAPI(
    title="Legal AI Multi-Task Inference API",
    description="REST API for Legal AI models across 50 specializations",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model storage
global_model = None
global_tokenizer = None
global_config = None
model_cache = {}


class LegalAIConfig:
    """Configuration for deployment"""
    MODEL_SIZES = ["7b", "13b", "70b"]
    DEFAULT_MODEL_SIZE = "7b"
    MAX_SEQUENCE_LENGTH = 2048
    MAX_BATCH_SIZE = 32
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Specialization configurations
    SPECIALIZATIONS = {
        0: "Argument Reconstruction AI",
        1: "Multi-Lawyer Team AI", 
        2: "Witness Evaluation AI",
        3: "Judicial Time AI",
        4: "Cross-Reference Precedent AI",
        5: "Deposition Verification AI",
        6: "Evidence Trajectory AI",
        7: "Predictive Jury AI",
        8: "Contract Threat Analysis AI",
        9: "Non-Disclosure Assessment AI",
        10: "Service-Level Arbitration AI",
        11: "Mergers & Compliance AI",
        12: "Intellectual Property Extraction AI",
        13: "Patent Argumentation AI",
        14: "Legal Consistency Examiner AI",
        15: "Regulatory Pact AI",
        16: "Regulatory Gap Exposer AI",
        17: "Dynamic Regulation Explainer AI",
        18: "Fine & Penalty Tracker AI",
        19: "Compliance Policy Logic AI",
        20: "Institutional Risk AI",
        21: "Sarbanes-Oxley Compliance AI",
        22: "Privacy & Notice AI",
        23: "Legal Responsibility Framework AI",
        24: "Criminal Intent Forecasting AI",
        25: "Crime Linkage Unifier AI",
        26: "Evidence Uncertainty Filter AI",
        27: "Law Enforcement Explainability AI",
        28: "DNA Trace Legality AI",
        29: "Illicit Transaction Examiner AI",
        30: "Scenario Reconstruction AI",
        31: "Witness Pattern Finder AI",
        32: "Probation/Parole Bias AI",
        33: "Geo-Treaty Reasoning AI",
        34: "Border Law Alignment AI",
        35: "Universal Human Rights AI",
        36: "Sovereignty Conflict Checker AI",
        37: "Supreme Court Trend AI",
        38: "Constitutional Amendment Checker AI",
        39: "Election Legality Engine AI",
        40: "Public Law Execution AI",
        41: "Legal Reasoning Extractor AI",
        42: "Legal Semantic Core AI",
        43: "Precedent Logic Resolver AI",
        44: "Legal Translation AI",
        45: "Judicial Outcome Attribution AI",
        46: "Opinion-Layer AI",
        47: "Predictive Clause Logic AI",
        48: "Legal Proof Engineering AI",
        49: "Deep Legal Explainability AI"
    }


class InferenceRequest(BaseModel):
    """Request model for Legal AI inference"""
    text: str = Field(..., description="Input text for legal analysis")
    specialization: Optional[str] = Field(None, description="Legal specialization name or ID")
    specialization_id: Optional[int] = Field(None, description="Specialization ID (0-49)")
    domain: Optional[str] = Field(None, description="Legal domain")
    max_length: int = Field(512, description="Maximum output length")
    temperature: float = Field(0.7, description="Sampling temperature")
    top_p: float = Field(0.9, description="Top-p sampling parameter")
    do_sample: bool = Field(True, description="Whether to use sampling")
    return_full_response: bool = Field(False, description="Return full model output")


class BatchInferenceRequest(BaseModel):
    """Request model for batch inference"""
    requests: List[InferenceRequest] = Field(..., description="List of inference requests")
    batch_size: Optional[int] = Field(None, description="Batch size for processing")


class InferenceResponse(BaseModel):
    """Response model for Legal AI inference"""
    input_text: str
    generated_text: str
    specialization: str
    specialization_id: int
    domain: str
    confidence: float
    processing_time: float
    model_info: Dict[str, Any]


class ModelInfo(BaseModel):
    """Model information response"""
    model_size: str
    total_parameters: int
    num_specializations: int
    device: str
    loaded_models: List[str]
    available_specializations: Dict[int, str]
    available_domains: Dict[int, str]


class LegalAIInferenceEngine:
    """Core inference engine for Legal AI models"""
    
    def __init__(self, model_size: str = "7b", device: str = None):
        self.model_size = model_size
        self.device = device or LegalAIConfig.DEVICE
        self.model = None
        self.tokenizer = None
        
        # Model configuration
        self.specialization_mapping = LegalAIConfig.SPECIALIZATIONS
        self.domain_mapping = {
            0: "Courtroom & Litigation",
            1: "Contract & Corporate Law", 
            2: "Compliance, Policy & Regulation",
            3: "Forensics, Criminal Law & Investigation",
            4: "International, Constitutional & Government",
            5: "Legal Reasoning, Semantics & Logic"
        }
        
    def load_model(self, model_path: str = None):
        """Load Legal AI model"""
        try:
            if model_path and Path(model_path).exists():
                # Load from saved checkpoint
                logger.info(f"Loading model from {model_path}")
                self.model = torch.load(model_path, map_location=self.device)
                if hasattr(self.model, 'module'):
                    self.model = self.model.module  # Remove DDP wrapper if present
            else:
                # Create new model for demonstration
                logger.info(f"Creating new {self.model_size} Legal AI model")
                self.model = create_legal_ai_model(
                    model_size=self.model_size,
                    num_specializations=50
                )
            
            self.model.to(self.device)
            self.model.eval()
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def infer(
        self,
        request: InferenceRequest,
        return_full_response: bool = False
    ) -> InferenceResponse:
        """Perform inference on a single request"""
        start_time = time.time()
        
        try:
            # Determine specialization
            specialization_id = self._resolve_specialization(request)
            
            # Prepare input
            input_ids, attention_mask = self._prepare_input(request.text)
            
            # Generate response
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    task_ids=torch.tensor([specialization_id]).to(self.device)
                )
                
                logits = outputs["logits"]
                
                # Generate text
                if request.do_sample:
                    generated_ids = self._generate_with_sampling(
                        logits, 
                        max_length=request.max_length,
                        temperature=request.temperature,
                        top_p=request.top_p
                    )
                else:
                    generated_ids = torch.argmax(logits, dim=-1)
                
                generated_text = self._decode_output(generated_ids[0])
            
            # Compute confidence (simplified)
            confidence = self._compute_confidence(logits)
            
            # Determine domain
            domain_id = specialization_id // 8
            domain = self.domain_mapping.get(domain_id, "General")
            specialization_name = self.specialization_mapping.get(specialization_id, "Unknown")
            
            processing_time = time.time() - start_time
            
            response = InferenceResponse(
                input_text=request.text,
                generated_text=generated_text,
                specialization=specialization_name,
                specialization_id=specialization_id,
                domain=domain,
                confidence=confidence,
                processing_time=processing_time,
                model_info={
                    "model_size": self.model_size,
                    "specialization_name": specialization_name,
                    "domain": domain,
                    "generation_params": {
                        "max_length": request.max_length,
                        "temperature": request.temperature,
                        "top_p": request.top_p,
                        "do_sample": request.do_sample
                    }
                }
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Inference error: {e}")
            raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
    
    def batch_infer(self, requests: List[InferenceRequest]) -> List[InferenceResponse]:
        """Perform batch inference"""
        responses = []
        
        # Group by specialization for efficiency
        specializations = {}
        for i, request in enumerate(requests):
            spec_id = self._resolve_specialization(request)
            if spec_id not in specializations:
                specializations[spec_id] = []
            specializations[spec_id].append((i, request))
        
        # Process each specialization batch
        for spec_id, request_batch in specializations.items():
            batch_inputs = []
            batch_indices = []
            
            for idx, request in request_batch:
                input_ids, attention_mask = self._prepare_input(request.text)
                batch_inputs.append({
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
                    'request': request
                })
                batch_indices.append(idx)
            
            # Process batch
            with torch.no_grad():
                # Stack inputs
                stacked_input_ids = torch.cat([item['input_ids'] for item in batch_inputs], dim=0)
                stacked_attention_mask = torch.cat([item['attention_mask'] for item in batch_inputs], dim=0)
                spec_ids = torch.tensor([spec_id] * len(batch_inputs)).to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=stacked_input_ids,
                    attention_mask=stacked_attention_mask,
                    task_ids=spec_ids
                )
                
                logits = outputs["logits"]
                
                # Generate for each item in batch
                for i, (idx, request) in enumerate(request_batch):
                    logit_slice = logits[i:i+1]  # Single item
                    
                    # Generate text
                    if request.do_sample:
                        generated_ids = self._generate_with_sampling(
                            logit_slice,
                            max_length=request.max_length,
                            temperature=request.temperature,
                            top_p=request.top_p
                        )
                    else:
                        generated_ids = torch.argmax(logit_slice, dim=-1)
                    
                    generated_text = self._decode_output(generated_ids[0])
                    confidence = self._compute_confidence(logit_slice)
                    
                    # Determine domain and specialization
                    domain_id = spec_id // 8
                    domain = self.domain_mapping.get(domain_id, "General")
                    specialization_name = self.specialization_mapping.get(spec_id, "Unknown")
                    
                    response = InferenceResponse(
                        input_text=request.text,
                        generated_text=generated_text,
                        specialization=specialization_name,
                        specialization_id=spec_id,
                        domain=domain,
                        confidence=confidence,
                        processing_time=0.0,  # Will be updated
                        model_info={
                            "model_size": self.model_size,
                            "specialization_name": specialization_name,
                            "domain": domain
                        }
                    )
                    
                    responses.append(response)
        
        # Sort responses back to original order
        responses = [resp for _, resp in sorted(zip(batch_indices, responses))]
        
        return responses
    
    def _resolve_specialization(self, request: InferenceRequest) -> int:
        """Resolve specialization from request"""
        if request.specialization_id is not None:
            return max(0, min(49, request.specialization_id))
        
        if request.specialization:
            # Find by name (case-insensitive, partial match)
            for spec_id, spec_name in self.specialization_mapping.items():
                if request.specialization.lower() in spec_name.lower():
                    return spec_id
        
        # Default to domain-based assignment
        if request.domain:
            domain_mapping = {
                "courtroom": 0, "litigation": 0,
                "contract": 8, "corporate": 8,
                "compliance": 16, "regulation": 16,
                "criminal": 24, "forensics": 24,
                "international": 33, "constitutional": 33,
                "reasoning": 41, "logic": 41
            }
            
            for domain_key, start_id in domain_mapping.items():
                if request.domain.lower() in domain_key:
                    return start_id
        
        # Default to general legal reasoning (41)
        return 41
    
    def _prepare_input(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prepare input for model"""
        # Tokenize text
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=LegalAIConfig.MAX_SEQUENCE_LENGTH // 2,
            return_tensors="pt"
        )
        
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        
        return input_ids, attention_mask
    
    def _generate_with_sampling(
        self,
        logits: torch.Tensor,
        max_length: int,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> torch.Tensor:
        """Generate text using sampling"""
        batch_size, seq_len, vocab_size = logits.shape
        
        # Apply temperature
        if temperature != 1.0:
            logits = logits / temperature
        
        # Apply top-p filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            
            # Remove tokens with cumulative probability above threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            for i in range(batch_size):
                indices_to_remove = sorted_indices[i][sorted_indices_to_remove[i]]
                logits[i][indices_to_remove] = -float('inf')
        
        # Sample next token
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs.view(-1, probs.size(-1)), 1)
        next_token = next_token.view(batch_size, -1)
        
        return next_token
    
    def _decode_output(self, token_ids: torch.Tensor) -> str:
        """Decode generated tokens to text"""
        # Convert to CPU and numpy for processing
        tokens = token_ids.cpu().numpy()
        
        # Decode using tokenizer
        try:
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        except:
            # Fallback to simple decoding
            text = " ".join(str(int(tok)) for tok in tokens if int(tok) > 0)
        
        return text
    
    def _compute_confidence(self, logits: torch.Tensor) -> float:
        """Compute confidence score for generation"""
        # Compute softmax probabilities
        probs = F.softmax(logits, dim=-1)
        
        # Get maximum probability
        max_prob = torch.max(probs).item()
        
        # Normalize to [0, 1] range
        confidence = min(max_prob, 1.0)
        
        return confidence


# Initialize global inference engine
inference_engine = LegalAIInferenceEngine()

# API Routes

@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information"""
    return {
        "service": "Legal AI Multi-Task Inference API",
        "version": "1.0.0",
        "description": "REST API for Legal AI models across 50 specializations",
        "endpoints": {
            "inference": "/inference",
            "batch_inference": "/batch_inference", 
            "model_info": "/model/info",
            "specializations": "/specializations",
            "health": "/health"
        },
        "documentation": "/docs"
    }


@app.get("/health", response_model=dict)
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "Legal AI Inference API",
        "model_loaded": global_model is not None
    }


@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get model information"""
    if global_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    total_params = sum(p.numel() for p in global_model.parameters())
    
    return ModelInfo(
        model_size=inference_engine.model_size,
        total_parameters=total_params,
        num_specializations=50,
        device=inference_engine.device,
        loaded_models=[inference_engine.model_size],
        available_specializations=LegalAIConfig.SPECIALIZATIONS,
        available_domains=inference_engine.domain_mapping
    )


@app.get("/specializations", response_model=dict)
async def get_specializations():
    """Get all available specializations"""
    return {
        "specializations": LegalAIConfig.SPECIALIZATIONS,
        "domains": inference_engine.domain_mapping,
        "total_specializations": len(LegalAIConfig.SPECIALIZATIONS),
        "total_domains": len(inference_engine.domain_mapping)
    }


@app.post("/inference", response_model=InferenceResponse)
async def single_inference(request: InferenceRequest):
    """Single inference endpoint"""
    if global_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate input
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty")
    
    try:
        response = inference_engine.infer(request)
        return response
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch_inference", response_model=List[InferenceResponse])
async def batch_inference_endpoint(request: BatchInferenceRequest):
    """Batch inference endpoint"""
    if global_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.requests:
        raise HTTPException(status_code=400, detail="No requests provided")
    
    if len(request.requests) > LegalAIConfig.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400, 
            detail=f"Batch size exceeds maximum of {LegalAIConfig.MAX_BATCH_SIZE}"
        )
    
    try:
        responses = inference_engine.batch_infer(request.requests)
        return responses
    except Exception as e:
        logger.error(f"Batch inference error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/load_model")
async def load_model_endpoint(model_size: str = "7b"):
    """Load or reload model"""
    try:
        if model_size not in LegalAIConfig.MODEL_SIZES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model size. Choose from: {LegalAIConfig.MODEL_SIZES}"
            )
        
        global global_model, global_tokenizer, global_config
        
        # Create new inference engine
        new_engine = LegalAIInferenceEngine(model_size=model_size)
        new_engine.load_model()
        
        # Update global state
        global_model = new_engine.model
        global_tokenizer = new_engine.tokenizer
        global_config = new_engine
        
        # Update reference
        inference_engine.model = new_engine.model
        inference_engine.tokenizer = new_engine.tokenizer
        inference_engine.model_size = model_size
        
        return {
            "status": "success",
            "message": f"Model {model_size} loaded successfully",
            "model_size": model_size,
            "device": inference_engine.device
        }
        
    except Exception as e:
        logger.error(f"Model loading error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")


# Startup and shutdown handlers

@app.on_event("startup")
async def startup_event():
    """Initialize model on startup"""
    logger.info("Starting Legal AI Inference API...")
    
    try:
        # Load default model
        inference_engine.load_model()
        
        # Update global references
        global global_model, global_tokenizer, global_config
        global_model = inference_engine.model
        global_tokenizer = inference_engine.tokenizer
        global_config = inference_engine
        
        logger.info("Legal AI Inference API startup completed successfully")
        
    except Exception as e:
        logger.error(f"Startup error: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down Legal AI Inference API...")
    
    # Clear model cache
    model_cache.clear()
    
    # Cleanup CUDA if used
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    logger.info("Legal AI Inference API shutdown completed")


def start_server(host: str = "0.0.0.0", port: int = 8000, model_size: str = "7b"):
    """Start the Legal AI inference server"""
    # Set environment variables
    os.environ["MODEL_SIZE"] = model_size
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Start server
    uvicorn.run(
        "legal_ai_deployment:app",
        host=host,
        port=port,
        reload=False,
        log_level="info"
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Legal AI Inference Server")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--model-size", choices=["7b", "13b", "70b"], default="7b", 
                       help="Model size to load")
    
    args = parser.parse_args()
    
    start_server(host=args.host, port=args.port, model_size=args.model_size)
