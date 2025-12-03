#!/bin/bash

"""
Legal AI Multi-Task LLM Deployment Script
Author: MiniMax Agent
Version: 1.0.0

Automated deployment script for Legal AI system across different environments.
"""

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default configuration
MODEL_SIZE="${MODEL_SIZE:-7b}"
DEPLOYMENT_ENV="${DEPLOYMENT_ENV:-local}"
API_PORT="${API_PORT:-8000}"
GPU_DEVICES="${GPU_DEVICES:-0}"
LOG_LEVEL="${LOG_LEVEL:-INFO}"

# Help function
show_help() {
    cat << EOF
Legal AI Multi-Task LLM Deployment Script

USAGE:
    ./deploy.sh [OPTIONS]

OPTIONS:
    -s, --model-size SIZE     Model size: 7b, 13b, 70b (default: 7b)
    -e, --env ENV            Deployment environment: local, docker, kubernetes (default: local)
    -p, --port PORT          API server port (default: 8000)
    -g, --gpu-devices DEV    GPU devices to use (default: 0)
    -l, --log-level LEVEL    Log level: DEBUG, INFO, WARNING, ERROR (default: INFO)
    -h, --help              Show this help message

EXAMPLES:
    ./deploy.sh --model-size 7b --env local --port 8000
    ./deploy.sh --model-size 13b --env docker --gpu-devices 0,1
    ./deploy.sh --model-size 70b --env kubernetes --log-level DEBUG

ENVIRONMENT VARIABLES:
    MODEL_SIZE          Default model size
    DEPLOYMENT_ENV      Default deployment environment  
    API_PORT            Default API port
    GPU_DEVICES         Default GPU devices
    LOG_LEVEL           Default logging level

EOF
}

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."
    
    # Check Python
    if ! command -v python3 &> /dev/null; then
        log_error "Python 3 is required but not installed"
        exit 1
    fi
    
    # Check pip
    if ! command -v pip3 &> /dev/null; then
        log_error "pip3 is required but not installed"
        exit 1
    fi
    
    # Check CUDA if GPU deployment
    if [[ "$DEPLOYMENT_ENV" != "local" ]] || [[ "$GPU_DEVICES" != "" ]]; then
        if ! command -v nvidia-smi &> /dev/null; then
            log_warning "NVIDIA drivers not detected - GPU acceleration may not work"
        fi
    fi
    
    log_success "Prerequisites check completed"
}

# Install dependencies
install_dependencies() {
    log_info "Installing Python dependencies..."
    
    if [ -f "requirements.txt" ]; then
        pip3 install -r requirements.txt
        log_success "Dependencies installed successfully"
    else
        log_warning "requirements.txt not found, skipping dependency installation"
    fi
}

# Setup environment
setup_environment() {
    log_info "Setting up deployment environment..."
    
    # Create necessary directories
    mkdir -p logs
    mkdir -p data/models
    mkdir -p data/logs
    mkdir -p checkpoints
    
    # Set environment variables
    export PYTHONPATH="${PYTHONPATH}:$(pwd)"
    
    log_success "Environment setup completed"
}

# Deploy locally
deploy_local() {
    log_info "Deploying Legal AI system locally..."
    
    # Check if model exists
    if [ ! -f "checkpoints/legal_ai_${MODEL_SIZE}_final.pt" ]; then
        log_warning "Model checkpoint not found: checkpoints/legal_ai_${MODEL_SIZE}_final.pt"
        log_info "Model will be created on first inference (may take longer)"
    fi
    
    # Set environment variables
    export MODEL_SIZE="$MODEL_SIZE"
    export API_PORT="$API_PORT"
    export GPU_DEVICES="$GPU_DEVICES"
    export LOG_LEVEL="$LOG_LEVEL"
    
    log_info "Starting Legal AI inference server on port $API_PORT"
    log_info "Model size: $MODEL_SIZE"
    log_info "GPU devices: $GPU_DEVICES"
    
    # Start the server
    if command -v python3 &> /dev/null; then
        python3 -m uvicorn deployment.legal_ai_deployment:app \
            --host 0.0.0.0 \
            --port $API_PORT \
            --log-level ${LOG_LEVEL,,} &
        
        SERVER_PID=$!
        echo $SERVER_PID > legal_ai_server.pid
        
        log_success "Legal AI server started (PID: $SERVER_PID)"
        log_info "API documentation: http://localhost:$API_PORT/docs"
        log_info "Health check: http://localhost:$API_PORT/health"
        log_info "Available specializations: http://localhost:$API_PORT/api/v1/specializations"
    else
        log_error "Python3 not found. Cannot start server."
        exit 1
    fi
}

# Deploy with Docker
deploy_docker() {
    log_info "Deploying Legal AI system with Docker..."
    
    # Build Docker image
    if [ -f "Dockerfile" ]; then
        log_info "Building Docker image..."
        docker build -t legal-ai-llm:latest .
        log_success "Docker image built successfully"
    else
        log_error "Dockerfile not found"
        exit 1
    fi
    
    # Run Docker container
    log_info "Starting Docker container..."
    docker run -d \
        --name legal-ai-server \
        -p $API_PORT:8000 \
        -e MODEL_SIZE=$MODEL_SIZE \
        -e GPU_DEVICES=$GPU_DEVICES \
        -e LOG_LEVEL=$LOG_LEVEL \
        --gpus '"device='$GPU_DEVICES'"' \
        legal-ai-llm:latest
    
    log_success "Docker container started"
    log_info "API documentation: http://localhost:$API_PORT/docs"
    log_info "Health check: http://localhost:$API_PORT/health"
}

# Deploy to Kubernetes
deploy_kubernetes() {
    log_info "Deploying Legal AI system to Kubernetes..."
    
    # Check if kubectl is available
    if ! command -v kubectl &> /dev/null; then
        log_error "kubectl is required for Kubernetes deployment"
        exit 1
    fi
    
    # Apply Kubernetes manifests
    if [ -f "deployment/kubernetes/deployment.yaml" ]; then
        log_info "Applying Kubernetes manifests..."
        kubectl apply -f deployment/kubernetes/deployment.yaml
        log_success "Kubernetes deployment completed"
        
        # Get service information
        kubectl get svc legal-ai-service
        kubectl get pods -l app=legal-ai-llm
    else
        log_error "Kubernetes deployment manifests not found"
        exit 1
    fi
}

# Run tests
run_tests() {
    log_info "Running Legal AI system tests..."
    
    if [ -d "tests" ] && [ -f "tests/test_legal_ai_system.py" ]; then
        log_info "Running pytest..."
        python3 -m pytest tests/ -v --tb=short
        
        if [ $? -eq 0 ]; then
            log_success "All tests passed"
        else
            log_error "Some tests failed"
            exit 1
        fi
    else
        log_warning "Test suite not found, skipping tests"
    fi
}

# Health check
health_check() {
    log_info "Performing health check..."
    
    local max_attempts=30
    local attempt=1
    
    while [ $attempt -le $max_attempts ]; do
        if curl -s http://localhost:$API_PORT/health > /dev/null 2>&1; then
            log_success "Health check passed"
            return 0
        fi
        
        log_info "Attempt $attempt/$max_attempts - waiting for server to start..."
        sleep 5
        ((attempt++))
    done
    
    log_error "Health check failed after $max_attempts attempts"
    return 1
}

# Cleanup function
cleanup() {
    log_info "Cleaning up..."
    
    # Stop local server if running
    if [ -f "legal_ai_server.pid" ]; then
        local pid=$(cat legal_ai_server.pid)
        if kill -0 $pid 2>/dev/null; then
            log_info "Stopping server (PID: $pid)..."
            kill $pid
            rm -f legal_ai_server.pid
        fi
    fi
}

# Parse command line arguments
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -s|--model-size)
                MODEL_SIZE="$2"
                shift 2
                ;;
            -e|--env)
                DEPLOYMENT_ENV="$2"
                shift 2
                ;;
            -p|--port)
                API_PORT="$2"
                shift 2
                ;;
            -g|--gpu-devices)
                GPU_DEVICES="$2"
                shift 2
                ;;
            -l|--log-level)
                LOG_LEVEL="$2"
                shift 2
                ;;
            -h|--help)
                show_help
                exit 0
                ;;
            *)
                log_error "Unknown option: $1"
                show_help
                exit 1
                ;;
        esac
    done
}

# Main deployment function
main() {
    log_info "Starting Legal AI Multi-Task LLM Deployment"
    log_info "Model Size: $MODEL_SIZE"
    log_info "Environment: $DEPLOYMENT_ENV"
    log_info "Port: $API_PORT"
    log_info "GPU Devices: $GPU_DEVICES"
    
    # Set up cleanup trap
    trap cleanup EXIT
    
    # Parse arguments
    parse_args "$@"
    
    # Run deployment steps
    check_prerequisites
    install_dependencies
    setup_environment
    
    # Run tests before deployment
    run_tests
    
    # Deploy based on environment
    case $DEPLOYMENT_ENV in
        local)
            deploy_local
            ;;
        docker)
            deploy_docker
            ;;
        kubernetes)
            deploy_kubernetes
            ;;
        *)
            log_error "Unknown deployment environment: $DEPLOYMENT_ENV"
            exit 1
            ;;
    esac
    
    # Wait for deployment and check health
    if [ "$DEPLOYMENT_ENV" = "local" ] || [ "$DEPLOYMENT_ENV" = "docker" ]; then
        health_check
    fi
    
    log_success "Legal AI system deployment completed successfully!"
    log_info "System is ready for inference across all 50 legal specializations"
}

# Check if script is being sourced or executed
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi