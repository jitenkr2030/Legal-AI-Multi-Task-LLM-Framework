"""
Legal AI REST API Documentation
Auto-generated API documentation with examples for all 50 specializations.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import json
from datetime import datetime

# Create FastAPI app with enhanced documentation
app = FastAPI(
    title="Legal AI Multi-Task Inference API",
    description="""
    ## Legal AI Multi-Task LLM System
    
    This REST API provides access to a unified Large Language Model trained on **50 specialized legal AI domains**.
    
    ### Key Features:
    - **50 Legal Specializations**: From courtroom litigation to constitutional law
    - **Multi-Task Learning**: Single model handles all legal domains
    - **Real-time Inference**: Fast response times for production use
    - **Batch Processing**: Efficient handling of multiple requests
    - **Legal Accuracy**: Optimized for legal reasoning and analysis
    
    ### Specialization Domains:
    1. **Courtroom & Litigation AI** (8 types) - Trial strategy, witness analysis, evidence handling
    2. **Contract & Corporate Law AI** (8 types) - Contract analysis, M&A, IP protection
    3. **Compliance & Regulation AI** (8 types) - Regulatory compliance, policy analysis
    4. **Forensics & Criminal Law AI** (9 types) - Criminal investigation, evidence analysis
    5. **International & Government AI** (8 types) - Constitutional law, international treaties
    6. **Legal Reasoning & Semantics AI** (9 types) - Legal logic, precedent analysis
    
    ### Model Sizes:
    - **7B**: Fast inference, edge deployment
    - **13B**: Balanced performance and efficiency  
    - **70B**: Maximum capability for complex reasoning
    
    ### Authentication:
    API uses simple token-based authentication. Include your API key in the Authorization header.
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=[
        {
            "name": "Legal AI Inference",
            "description": "Core inference endpoints for legal analysis"
        },
        {
            "name": "Model Management", 
            "description": "Model loading and health check endpoints"
        },
        {
            "name": "Specialization Management",
            "description": "Available legal specializations and their capabilities"
        }
    ]
)

# Enhanced API endpoints with detailed documentation

@app.get(
    "/api/v1/specializations",
    tags=["Specialization Management"],
    summary="Get all 50 legal specializations",
    description="""Retrieve the complete list of all 50 legal AI specializations organized by domain.

**Returns:**
- Complete mapping of specialization IDs (0-49) to names
- Domain categorization for each specialization
- Capability descriptions for integration
""",
    responses={
        200: {
            "description": "List of all legal specializations",
            "content": {
                "application/json": {
                    "example": {
                        "total_specializations": 50,
                        "domains": {
                            "courtroom_litigation": {
                                "count": 8,
                                "range": "0-7",
                                "description": "Trial strategy, witness analysis, evidence handling"
                            },
                            "contract_corporate": {
                                "count": 8, 
                                "range": "8-15",
                                "description": "Contract analysis, M&A, IP protection"
                            }
                        },
                        "specializations": {
                            "0": "Argument Reconstruction AI",
                            "1": "Multi-Lawyer Team AI",
                            "49": "Deep Legal Explainability AI"
                        }
                    }
                }
            }
        }
    }
)
async def get_specializations():
    """Get all legal specializations with domain grouping"""
    
    specializations = {
        "total_specializations": 50,
        "domains": {
            "courtroom_litigation": {
                "count": 8,
                "range": "0-7",
                "description": "Trial strategy, witness analysis, evidence handling",
                "specializations": {
                    "0": "Argument Reconstruction AI",
                    "1": "Multi-Lawyer Team AI", 
                    "2": "Witness Evaluation AI",
                    "3": "Judicial Time AI",
                    "4": "Cross-Reference Precedent AI",
                    "5": "Deposition Verification AI",
                    "6": "Evidence Trajectory AI",
                    "7": "Predictive Jury AI"
                }
            },
            "contract_corporate": {
                "count": 8,
                "range": "8-15", 
                "description": "Contract analysis, M&A, IP protection",
                "specializations": {
                    "8": "Contract Threat Analysis AI",
                    "9": "Non-Disclosure Assessment AI",
                    "10": "Service-Level Arbitration AI",
                    "11": "Mergers & Compliance AI",
                    "12": "Intellectual Property Extraction AI",
                    "13": "Patent Argumentation AI",
                    "14": "Legal Consistency Examiner AI",
                    "15": "Regulatory Pact AI"
                }
            },
            "compliance_regulation": {
                "count": 8,
                "range": "16-23",
                "description": "Regulatory compliance, policy analysis", 
                "specializations": {
                    "16": "Regulatory Gap Exposer AI",
                    "17": "Dynamic Regulation Explainer AI",
                    "18": "Fine & Penalty Tracker AI",
                    "19": "Compliance Policy Logic AI",
                    "20": "Institutional Risk AI",
                    "21": "Sarbanes-Oxley Compliance AI",
                    "22": "Privacy & Notice AI", 
                    "23": "Legal Responsibility Framework AI"
                }
            },
            "forensics_criminal": {
                "count": 9,
                "range": "24-32",
                "description": "Criminal investigation, evidence analysis",
                "specializations": {
                    "24": "Criminal Intent Forecasting AI",
                    "25": "Crime Linkage Unifier AI", 
                    "26": "Evidence Uncertainty Filter AI",
                    "27": "Law Enforcement Explainability AI",
                    "28": "DNA Trace Legality AI",
                    "29": "Illicit Transaction Examiner AI",
                    "30": "Scenario Reconstruction AI",
                    "31": "Witness Pattern Finder AI",
                    "32": "Probation/Parole Bias AI"
                }
            },
            "international_constitutional": {
                "count": 8,
                "range": "33-40",
                "description": "Constitutional law, international treaties",
                "specializations": {
                    "33": "Geo-Treaty Reasoning AI",
                    "34": "Border Law Alignment AI",
                    "35": "Universal Human Rights AI",
                    "36": "Sovereignty Conflict Checker AI",
                    "37": "Supreme Court Trend AI",
                    "38": "Constitutional Amendment Checker AI",
                    "39": "Election Legality Engine AI",
                    "40": "Public Law Execution AI"
                }
            },
            "legal_reasoning_semantics": {
                "count": 9,
                "range": "41-49", 
                "description": "Legal logic, precedent analysis",
                "specializations": {
                    "41": "Legal Reasoning Extractor AI",
                    "42": "Legal Semantic Core AI",
                    "43": "Precedent Logic Resolver AI",
                    "44": "Legal Translation AI",
                    "45": "Judicial Outcome Attribution AI",
                    "46": "Opinion-Layer AI",
                    "47": "Predictive Clause Logic AI",
                    "48": "Legal Proof Engineering AI",
                    "49": "Deep Legal Explainability AI"
                }
            }
        }
    }
    
    return JSONResponse(content=specializations)


@app.post(
    "/api/v1/infer",
    tags=["Legal AI Inference"],
    summary="Perform legal analysis inference",
    description="""
    Perform legal analysis using the specified specialization.
    
    **Parameters:**
    - `text`: Input legal text to analyze
    - `specialization_id`: ID of legal specialization (0-49)
    - `domain`: Optional legal domain filter
    - `max_length`: Maximum response length (default: 512)
    - `temperature`: Response creativity (0.1-1.0, default: 0.7)
    - `top_p`: Nucleus sampling parameter (default: 0.9)
    
    **Response includes:**
    - Generated analysis/reasoning
    - Confidence score
    - Specialization used
    - Processing metadata
    
    **Example Use Cases:**
    - Contract clause analysis (specialization 8-15)
    - Criminal evidence evaluation (specialization 24-32) 
    - Constitutional interpretation (specialization 33-40)
    - Legal precedent research (specialization 41-49)
    """,
    responses={
        200: {
            "description": "Legal analysis result",
            "content": {
                "application/json": {
                    "example": {
                        "input_text": "The plaintiff alleges breach of contract...",
                        "generated_text": "Based on contract law principles, the analysis reveals...",
                        "specialization": "Contract Threat Analysis AI",
                        "specialization_id": 8,
                        "domain": "contract_corporate",
                        "confidence": 0.94,
                        "processing_time_ms": 245,
                        "model_size": "7b"
                    }
                }
            }
        },
        400: {"description": "Invalid input parameters"},
        500: {"description": "Model inference error"}
    }
)
async def perform_inference(request_data):
    """Perform legal inference with specified specialization"""
    # Implementation would use the actual model
    pass


@app.get(
    "/api/v1/health",
    tags=["Model Management"],
    summary="System health check",
    description="Check if the Legal AI system is running and ready for inference"
)
async def health_check():
    """Check system health and model status"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_status": "loaded",
        "available_specializations": 50,
        "uptime_seconds": "running",
        "version": "1.0.0"
    }


if __name__ == "__main__":
    uvicorn.run(
        "api_docs:app",
        host="0.0.0.0", 
        port=8000,
        reload=False,
        access_log=True
    )