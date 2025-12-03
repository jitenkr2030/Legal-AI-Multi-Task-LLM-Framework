"""
Legal AI Multi-Task LLM - Comprehensive Example Usage
Author: MiniMax Agent
Version: 1.0.0

Complete example demonstrating how to use the Legal AI system
from model creation to deployment and inference across all 50 specializations.
"""

import os
import sys
import torch
import json
import logging
from pathlib import Path
from datetime import datetime
import asyncio
import argparse
from typing import Dict, List, Optional

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

# Import Legal AI components
from legal_ai_llm.models.architectures.base_architecture import create_legal_ai_model
from legal_ai_llm.training.multi_task.trainer import LegalAIMultiTaskTrainer
from legal_ai_llm.data.preprocessing import LegalDataPreprocessor, PreprocessingConfig
from legal_ai_llm.evaluation.legal_benchmarks import LegalBenchmarkEvaluator
from legal_ai_llm.deployment.legal_ai_deployment import start_server, InferenceRequest, LegalAIInferenceEngine

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LegalAIExampleRunner:
    """Complete example runner for Legal AI Multi-Task LLM"""
    
    def __init__(self, model_size: str = "7b", output_dir: str = None):
        self.model_size = model_size
        self.output_dir = Path(output_dir) if output_dir else Path("legal_ai_examples")
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.model = None
        self.preprocessor = None
        self.evaluator = None
        self.inference_engine = None
        
        logger.info(f"Initialized Legal AI Example Runner with {model_size} model")
    
    def run_complete_example(self):
        """Run the complete Legal AI example workflow"""
        print("\n" + "="*80)
        print("🚀 LEGAL AI MULTI-TASK LLM - COMPLETE EXAMPLE")
        print("="*80)
        print(f"Model Size: {self.model_size}")
        print(f"Output Directory: {self.output_dir}")
        print()
        
        try:
            # Step 1: Model Creation and Architecture
            print("📋 Step 1: Creating Legal AI Model Architecture...")
            self._create_model()
            
            # Step 2: Data Preprocessing
            print("📊 Step 2: Preprocessing Legal Training Data...")
            self._preprocess_data()
            
            # Step 3: Model Training (Demonstration)
            print("🏋️ Step 3: Training Legal AI Model...")
            self._train_model_demo()
            
            # Step 4: Model Evaluation
            print("📈 Step 4: Evaluating Model Performance...")
            self._evaluate_model()
            
            # Step 5: Inference and Deployment
            print("🔍 Step 5: Running Inference and Deployment Demo...")
            self._demo_inference()
            
            # Step 6: Specialization Showcase
            print("⚖️ Step 6: Showcasing All 50 Legal Specializations...")
            self._showcase_specializations()
            
            print("\n✅ Legal AI Example completed successfully!")
            print(f"📁 Results saved to: {self.output_dir}")
            
        except Exception as e:
            logger.error(f"Example failed: {e}")
            raise
    
    def _create_model(self):
        """Create and configure Legal AI model"""
        print(f"   Creating {self.model_size} Legal AI model...")
        
        # Create model using factory function
        self.model = create_legal_ai_model(
            model_size=self.model_size,
            num_specializations=50,
            curriculum_learning=True,
            progressive_difficulty=True,
            specialization_weight=1.0
        )
        
        # Move to device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        
        # Log model information
        total_params = sum(p.numel() for p in self.model.parameters())
        model_size_gb = total_params * 4 / (1024**3)  # FP32 size
        
        print(f"   ✅ Model created with {total_params:,} parameters (~{model_size_gb:.1f} GB)")
        
        # Save model architecture info
        arch_info = {
            "model_size": self.model_size,
            "total_parameters": total_params,
            "estimated_memory_gb": model_size_gb,
            "num_specializations": 50,
            "device": str(device)
        }
        
        with open(self.output_dir / "model_architecture.json", 'w') as f:
            json.dump(arch_info, f, indent=2)
    
    def _preprocess_data(self):
        """Preprocess legal training data"""
        print("   Initializing data preprocessor...")
        
        # Configure preprocessing
        config = PreprocessingConfig(
            max_length=2048,
            tokenizer_name="meta-llama/Llama-2-7b-hf",
            legal_vocab_size=100000,
            min_text_length=50,
            max_text_length=50000,
            quality_threshold=0.7,
            remove_citations=True,
            normalize_case=True,
            clean_whitespace=True,
            preserve_structure=True,
            extract_dates=True,
            extract_parties=True,
            extract_legal_terms=True
        )
        
        self.preprocessor = LegalDataPreprocessor(config)
        
        # Create synthetic training data (in real implementation, load from legal databases)
        print("   Generating synthetic legal training data...")
        train_documents = self.preprocessor._create_synthetic_documents()
        val_documents = self.preprocessor._create_synthetic_documents()[:1000]  # Smaller validation set
        
        # Preprocess documents
        train_processed = self.preprocessor.preprocess_documents(train_documents)
        val_processed = self.preprocessor.preprocess_documents(val_documents)
        
        print(f"   ✅ Processed {len(train_processed)} training documents")
        print(f"   ✅ Processed {len(val_processed)} validation documents")
        
        # Create training dataset
        dataset_path = self.output_dir / "training_dataset.json"
        self.preprocessor.create_training_dataset(train_processed, str(dataset_path))
        
        # Get dataset statistics
        stats = self.preprocessor.get_dataset_statistics()
        print(f"   📊 Dataset statistics saved to: dataset_stats.json")
        
        with open(self.output_dir / "dataset_stats.json", 'w') as f:
            json.dump(stats, f, indent=2)
    
    def _train_model_demo(self):
        """Demonstrate model training (simplified for example)"""
        print("   Starting model training demonstration...")
        
        # This would normally involve:
        # 1. Creating data loaders
        # 2. Setting up trainer
        # 3. Running full training loop
        
        # For demo purposes, we'll simulate training progress
        print("   ⚠️  Note: Full training requires significant compute resources")
        print("   📝 This demo shows the training setup process...")
        
        # Create training configuration (simplified)
        training_config = {
            "model_size": self.model_size,
            "num_specializations": 50,
            "estimated_training_time_hours": 24,  # Estimated for 7B model
            "required_gpu_memory_gb": 40,  # For training
            "recommended_batch_size": 8,  # For 7B model
            "training_strategy": "multi_task_learning",
            "curriculum_learning": True,
            "progressive_difficulty": True,
            "distributed_training": True
        }
        
        # Save training config
        with open(self.output_dir / "training_config.json", 'w') as f:
            json.dump(training_config, f, indent=2)
        
        print("   ✅ Training configuration prepared")
        print("   💡 To run actual training, use:")
        print(f"      python legal_ai_llm/training/legal_ai_{self.model_size}_train.py")
    
    def _evaluate_model(self):
        """Evaluate model performance"""
        print("   Initializing benchmark evaluator...")
        
        # Create evaluator
        self.evaluator = LegalBenchmarkEvaluator()
        
        # Create synthetic test data
        test_samples = 5000  # Smaller for demo
        synthetic_data = torch.randint(0, 32000, (test_samples, 512))
        synthetic_labels = torch.randint(0, 32000, (test_samples, 512))
        synthetic_attention = torch.ones(test_samples, 512)
        synthetic_task_ids = torch.randint(0, 50, (test_samples,))
        synthetic_domain_ids = torch.randint(0, 6, (test_samples,))
        
        from torch.utils.data import TensorDataset, DataLoader
        test_dataset = TensorDataset(
            synthetic_data, synthetic_labels, synthetic_attention, 
            synthetic_task_ids, synthetic_domain_ids
        )
        test_dataloader = DataLoader(test_dataset, batch_size=32)
        
        # Run evaluation
        print("   Running comprehensive model evaluation...")
        metrics = self.evaluator.evaluate_model(self.model, test_dataloader)
        
        # Generate and save report
        report = self.evaluator.generate_evaluation_report(metrics)
        
        # Save results
        with open(self.output_dir / "evaluation_metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)
        
        with open(self.output_dir / "evaluation_report.md", 'w') as f:
            f.write(report)
        
        # Create performance plots
        self.evaluator.create_performance_plots(metrics, str(self.output_dir))
        
        print(f"   ✅ Evaluation completed")
        print(f"   📊 Overall accuracy: {metrics['overall_accuracy']:.4f}")
        print(f"   📈 Language modeling perplexity: {metrics.get('language_modeling_perplexity', 'N/A')}")
        
        # Print domain performance
        if 'domain_accuracy' in metrics:
            print("\n   Domain Performance:")
            for domain, accuracy in metrics['domain_accuracy'].items():
                print(f"      {domain}: {accuracy:.4f}")
    
    def _demo_inference(self):
        """Demonstrate inference capabilities"""
        print("   Setting up inference engine...")
        
        # Initialize inference engine
        self.inference_engine = LegalAIInferenceEngine(model_size=self.model_size)
        
        # Load model (using synthetic for demo)
        try:
            self.inference_engine.load_model()
        except:
            print("   ⚠️  Using synthetic model for inference demo")
            # Create a simple model for demonstration
            from legal_ai_llm.models.architectures.base_architecture import create_legal_ai_model
            self.inference_engine.model = create_legal_ai_model(self.model_size, 50)
            self.inference_engine.model.eval()
        
        # Demo inference requests
        demo_requests = [
            InferenceRequest(
                text="Analyze the opposing counsel's arguments in this contract dispute case",
                specialization="Argument Reconstruction",
                max_length=200,
                temperature=0.7
            ),
            InferenceRequest(
                text="Evaluate the credibility of witness statements in this deposition",
                specialization="Witness Evaluation",
                max_length=200,
                temperature=0.7
            ),
            InferenceRequest(
                text="Identify potential risks in this merger agreement",
                specialization="Mergers & Compliance",
                max_length=200,
                temperature=0.7
            )
        ]
        
        print("   Running inference on demo requests...")
        
        for i, request in enumerate(demo_requests):
            print(f"\n   🔍 Inference Request {i+1}:")
            print(f"      Input: {request.text[:100]}...")
            print(f"      Specialization: {request.specialization}")
            
            try:
                response = self.inference_engine.infer(request)
                
                print(f"      ✅ Generated: {response.generated_text[:100]}...")
                print(f"      🎯 Confidence: {response.confidence:.3f}")
                print(f"      ⏱️  Processing time: {response.processing_time:.3f}s")
                
            except Exception as e:
                print(f"      ❌ Inference failed: {e}")
        
        # Save inference demo results
        inference_demo = {
            "timestamp": datetime.now().isoformat(),
            "model_size": self.model_size,
            "demo_requests": [req.dict() for req in demo_requests],
            "status": "completed"
        }
        
        with open(self.output_dir / "inference_demo.json", 'w') as f:
            json.dump(inference_demo, f, indent=2, default=str)
    
    def _showcase_specializations(self):
        """Showcase all 50 legal AI specializations"""
        print("   Generating specialization showcase...")
        
        # Define all 50 specializations
        specializations = {
            # Courtroom & Litigation AI (0-7)
            0: "Argument Reconstruction AI - Rebuilds opposing arguments before they are spoken",
            1: "Multi-Lawyer Team AI - Acts as virtual team: researcher + analyst + drafter",
            2: "Witness Evaluation AI - Flags contradictions in witness statements",
            3: "Judicial Time AI - Predicts case duration, delays, time-to-verdict",
            4: "Cross-Reference Precedent AI - Finds hidden connections between cases",
            5: "Deposition Verification AI - Checks depositions for accuracy & consistency",
            6: "Evidence Trajectory AI - Predicts which evidence will matter most",
            7: "Predictive Jury AI - Models jury behavior, sentiment, and case impact",
            
            # Contract & Corporate Law AI (8-15)
            8: "Contract Threat Analysis AI - Detects hidden risks in corporate agreements",
            9: "Non-Disclosure Assessment AI - Checks enforceability, loopholes, gaps",
            10: "Service-Level Arbitration AI - Predicts disputes in SLAs & resolution",
            11: "Mergers & Compliance AI - Checks M&A for anti-competition risks",
            12: "IP Extraction AI - Identifies IP ownership, expiry, overlap, conflicts",
            13: "Patent Argumentation AI - Generates legal arguments for patent claims",
            14: "Legal Consistency Examiner AI - Ensures clauses don't contradict",
            15: "Regulatory Pact AI - Ensures corporate agreements comply with laws",
            
            # Compliance, Policy & Regulation AI (16-23)
            16: "Regulatory Gap Exposer AI - Finds missing controls that violate regulations",
            17: "Dynamic Regulation Explainer AI - Explains new laws in real-time",
            18: "Fine & Penalty Tracker AI - Predicts risk of fines for actions",
            19: "Compliance Policy Logic AI - Converts policies into machine rules",
            20: "Institutional Risk AI - Scans institutions for legal risks",
            21: "SOX Compliance AI - Specialized Sarbanes-Oxley audit solution",
            22: "Privacy & Notice AI - Ensures GDPR/DPDP privacy notices compliant",
            23: "Legal Responsibility Framework AI - Checks liability in systems",
            
            # Forensics, Criminal Law & Investigation AI (24-32)
            24: "Criminal Intent Forecasting AI - Analyzes behavior for risk detection",
            25: "Crime Linkage Unifier AI - Connects crimes with similar patterns",
            26: "Evidence Uncertainty Filter AI - Estimates uncertainty in evidence",
            27: "Law Enforcement Explainability AI - Makes policing AI explainable",
            28: "DNA Trace Legality AI - Checks legality of genetic evidence usage",
            29: "Illicit Transaction Examiner AI - Detects criminal financial patterns",
            30: "Scenario Reconstruction AI - Rebuilds crime scenes from evidence",
            31: "Witness Pattern Finder AI - Detects contradictory witness statements",
            32: "Probation/Parole Bias AI - Flags algorithmic bias in decisions",
            
            # International, Constitutional & Government AI (33-40)
            33: "Geo-Treaty Reasoning AI - Reads international treaties & conflicts",
            34: "Border Law Alignment AI - Tracks immigration, customs, trade law",
            35: "Universal Human Rights AI - Detects policy rights violations",
            36: "Sovereignty Conflict Checker AI - Finds contradictions in laws",
            37: "Supreme Court Trend AI - Predicts judicial trends at highest level",
            38: "Constitutional Amendment Checker AI - Validates amendments",
            39: "Election Legality Engine AI - Ensures elections follow frameworks",
            40: "Public Law Execution AI - Tests if government actions violate law",
            
            # Legal Reasoning, Semantics & Logic AI (41-49)
            41: "Legal Reasoning Extractor AI - Extracts reasoning trees from judgments",
            42: "Legal Semantic Core AI - Understands legal meaning beyond text",
            43: "Precedent Logic Resolver AI - Resolves contradictory legal precedents",
            44: "Legal Translation AI - Translates statutes with meaning preserved",
            45: "Judicial Outcome Attribution AI - Explains evidence influence on judges",
            46: "Opinion-Layer AI - Generates legal opinions from multi-source knowledge",
            47: "Predictive Clause Logic AI - Forecasts clause behavior in disputes",
            48: "Legal Proof Engineering AI - Builds mathematical/legal proofs",
            49: "Deep Legal Explainability AI - Provides multi-layered legal explanations"
        }
        
        # Group by domains
        domains = {
            "Courtroom & Litigation AI": list(range(0, 8)),
            "Contract & Corporate Law AI": list(range(8, 16)),
            "Compliance, Policy & Regulation AI": list(range(16, 24)),
            "Forensics, Criminal Law & Investigation AI": list(range(24, 33)),
            "International, Constitutional & Government AI": list(range(33, 41)),
            "Legal Reasoning, Semantics & Logic AI": list(range(41, 50))
        }
        
        # Generate showcase document
        showcase_content = []
        showcase_content.append("# Legal AI Multi-Task LLM - 50 Specializations Showcase")
        showcase_content.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        showcase_content.append("")
        showcase_content.append(f"This document showcases all {len(specializations)} legal AI specializations")
        showcase_content.append("supported by the Legal AI Multi-Task LLM system.")
        showcase_content.append("")
        
        for domain, spec_ids in domains.items():
            showcase_content.append(f"## {domain}")
            showcase_content.append("")
            
            for spec_id in spec_ids:
                if spec_id in specializations:
                    specialization = specializations[spec_id]
                    showcase_content.append(f"### {spec_id:02d}. {specialization}")
                    showcase_content.append("")
                    
                    # Add usage examples
                    showcase_content.append("**Usage Examples:**")
                    showcase_content.append("```python")
                    showcase_content.append(f'request = InferenceRequest(')
                    showcase_content.append(f'    text="Legal analysis prompt here",')
                    showcase_content.append(f'    specialization_id={spec_id}')
                    showcase_content.append(')')
                    showcase_content.append("response = inference_engine.infer(request)")
                    showcase_content.append("```")
                    showcase_content.append("")
                    
                    showcase_content.append("**API Endpoint:**")
                    showcase_content.append(f"`POST /inference` with `specialization_id: {spec_id}`")
                    showcase_content.append("")
                    showcase_content.append("---")
                    showcase_content.append("")
        
        showcase_content.append("## Deployment and Usage")
        showcase_content.append("")
        showcase_content.append("### Model Sizes")
        showcase_content.append("- **7B**: ~7 billion parameters, optimized for fast deployment")
        showcase_content.append("- **13B**: ~13 billion parameters, balanced performance and efficiency")
        showcase_content.append("- **70B**: ~70 billion parameters, maximum capability for complex reasoning")
        showcase_content.append("")
        showcase_content.append("### Getting Started")
        showcase_content.append("```bash")
        showcase_content.append("# Install dependencies")
        showcase_content.append("pip install -r requirements.txt")
        showcase_content.append("")
        showcase_content.append("# Train model")
        showcase_content.append("python legal_ai_llm/training/legal_ai_7b_train.py")
        showcase_content.append("")
        showcase_content.append("# Start inference server")
        showcase_content.append("python legal_ai_llm/deployment/legal_ai_deployment.py --model-size 7b")
        showcase_content.append("```")
        showcase_content.append("")
        showcase_content.append("---")
        showcase_content.append("*Generated by Legal AI Multi-Task LLM*")
        
        # Save showcase
        showcase_path = self.output_dir / "50_specializations_showcase.md"
        with open(showcase_path, 'w') as f:
            f.write("\n".join(showcase_content))
        
        print(f"   ✅ Specializations showcase saved to: {showcase_path}")
        print(f"   📋 Total specializations documented: {len(specializations)}")
        print(f"   🏛️ Legal domains covered: {len(domains)}")


async def main():
    """Main example function"""
    parser = argparse.ArgumentParser(description="Legal AI Multi-Task LLM Example")
    parser.add_argument("--model-size", choices=["7b", "13b", "70b"], default="7b",
                       help="Model size to use for example")
    parser.add_argument("--output-dir", default=None,
                       help="Output directory for example results")
    parser.add_argument("--steps", nargs="+", 
                       choices=["model", "data", "train", "eval", "inference", "showcase", "all"],
                       default=["all"],
                       help="Which steps to run")
    
    args = parser.parse_args()
    
    # Initialize runner
    runner = LegalAIExampleRunner(
        model_size=args.model_size,
        output_dir=args.output_dir
    )
    
    # Run selected steps
    if "all" in args.steps:
        runner.run_complete_example()
    else:
        print(f"Running selected steps: {args.steps}")
        
        if "model" in args.steps:
            runner._create_model()
        if "data" in args.steps:
            runner._preprocess_data()
        if "train" in args.steps:
            runner._train_model_demo()
        if "eval" in args.steps:
            runner._evaluate_model()
        if "inference" in args.steps:
            runner._demo_inference()
        if "showcase" in args.steps:
            runner._showcase_specializations()


if __name__ == "__main__":
    print("🏛️  Legal AI Multi-Task LLM - Complete Example System")
    print("=" * 60)
    print("This example demonstrates the complete Legal AI workflow:")
    print("• Model Architecture Creation")
    print("• Data Preprocessing for 50 Legal Specializations")
    print("• Multi-Task Training Framework")
    print("• Comprehensive Evaluation System")
    print("• Real-time Inference API")
    print("• Deployment and Production Usage")
    print("=" * 60)
    print()
    
    # Check for demo mode
    if len(sys.argv) == 1:
        print("🚀 Starting complete Legal AI example demonstration...")
        print("This will create models, preprocess data, and showcase all capabilities.")
        print()
        
        # Run the complete example
        import asyncio
        asyncio.run(main())
    else:
        # Parse command line arguments
        import asyncio
        asyncio.run(main())
