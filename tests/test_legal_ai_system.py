"""
Legal AI System Test Suite
Comprehensive testing for all 50 specializations and system components.
"""

import pytest
import torch
import asyncio
from pathlib import Path
import sys

# Add project root
sys.path.append(str(Path(__file__).parent.parent))

from legal_ai_llm.models.architectures.base_architecture import create_legal_ai_model
from legal_ai_llm.deployment.legal_ai_deployment import LegalAIInferenceEngine
from legal_ai_llm.evaluation.legal_benchmarks import LegalBenchmarkEvaluator


class TestLegalAIArchitecture:
    """Test model architecture and specializations"""
    
    @pytest.fixture
    def model_7b(self):
        """Create 7B model for testing"""
        return create_legal_ai_model(
            model_size="7b", 
            num_specializations=50
        )
    
    def test_model_creation_7b(self, model_7b):
        """Test 7B model creation"""
        assert model_7b is not None
        total_params = sum(p.numel() for p in model_7b.parameters())
        assert total_params > 7_000_000_000  # Should be ~7B parameters
        
    def test_model_creation_13b(self):
        """Test 13B model creation"""
        model = create_legal_ai_model(model_size="13b", num_specializations=50)
        assert model is not None
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params > 13_000_000_000  # Should be ~13B parameters
        
    def test_model_creation_70b(self):
        """Test 70B model creation"""
        model = create_legal_ai_model(model_size="70b", num_specializations=50)
        assert model is not None
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params > 70_000_000_000  # Should be ~70B parameters


class TestSpecializations:
    """Test all 50 legal specializations"""
    
    @pytest.fixture
    def model(self):
        return create_legal_ai_model(model_size="7b", num_specializations=50)
    
    @pytest.mark.parametrize("specialization_id", range(50))
    def test_specialization_forward_pass(self, model, specialization_id):
        """Test forward pass for each specialization"""
        batch_size = 4
        seq_length = 128
        
        # Create dummy input
        input_ids = torch.randint(0, 1000, (batch_size, seq_length))
        attention_mask = torch.ones(batch_size, seq_length)
        
        # Forward pass with specialization
        try:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                specialization_ids=specialization_id
            )
            assert outputs is not None
            assert outputs.logits.shape[0] == batch_size
        except Exception as e:
            pytest.fail(f"Forward pass failed for specialization {specialization_id}: {e}")


class TestDeployment:
    """Test deployment components"""
    
    def test_inference_engine_initialization(self):
        """Test inference engine creation"""
        engine = LegalAIInferenceEngine()
        assert engine is not None
        assert len(engine.specialization_mapping) == 50
        
    def test_specialization_mapping(self):
        """Test specialization name mapping"""
        engine = LegalAIInferenceEngine()
        
        # Test specific specializations
        expected_mappings = {
            0: "Argument Reconstruction AI",
            1: "Multi-Lawyer Team AI",
            24: "Criminal Intent Forecasting AI",
            49: "Deep Legal Explainability AI"
        }
        
        for spec_id, expected_name in expected_mappings.items():
            assert engine.specialization_mapping[spec_id] == expected_name


class TestEvaluation:
    """Test evaluation system"""
    
    @pytest.fixture
    def evaluator(self):
        return LegalBenchmarkEvaluator()
    
    def test_evaluator_creation(self, evaluator):
        """Test evaluator initialization"""
        assert evaluator is not None
        assert len(evaluator.specializations) == 50
        
    def test_benchmark_metrics(self, evaluator):
        """Test benchmark metric calculation"""
        # Generate dummy predictions and targets
        batch_size = 32
        num_classes = 50
        
        predictions = torch.randint(0, num_classes, (batch_size,))
        targets = torch.randint(0, num_classes, (batch_size,))
        
        # Test accuracy calculation
        accuracy = evaluator._calculate_accuracy(predictions, targets)
        assert 0.0 <= accuracy <= 1.0
        
        # Test F1 score calculation
        f1_score = evaluator._calculate_f1_score(predictions, targets, num_classes)
        assert 0.0 <= f1_score <= 1.0


class TestDataPreprocessing:
    """Test data preprocessing components"""
    
    def test_legal_text_cleaning(self):
        """Test legal text cleaning functionality"""
        from legal_ai_llm.data.preprocessing import LegalDataPreprocessor
        
        preprocessor = LegalDataPreprocessor()
        
        # Test legal text with citations
        legal_text = "According to the Supreme Court case Brown v. Board of Education (1954), the court held that..."
        cleaned_text = preprocessor.clean_legal_text(legal_text)
        
        assert isinstance(cleaned_text, str)
        assert len(cleaned_text) > 0
        
    def test_specialization_labeling(self):
        """Test specialization labeling"""
        from legal_ai_llm.data.preprocessing import LegalDataPreprocessor
        
        preprocessor = LegalDataPreprocessor()
        
        # Test different legal domains
        contract_text = "This contract shall be governed by the laws of Delaware..."
        litigation_text = "The plaintiff moves for summary judgment..."
        
        # Check that texts can be labeled for specializations
        contract_specialization = preprocessor.infer_specialization(contract_text)
        litigation_specialization = preprocessor.infer_specialization(litigation_text)
        
        assert contract_specialization is not None
        assert litigation_specialization is not None
        assert 0 <= contract_specialization < 50
        assert 0 <= litigation_specialization < 50


# Performance and Load Testing
class TestPerformance:
    """Test system performance characteristics"""
    
    def test_inference_latency(self):
        """Test inference latency requirements"""
        # This would test that inference completes within acceptable time
        pass
        
    def test_batch_processing(self):
        """Test batch processing capabilities"""
        # This would test batch inference performance
        pass
        
    def test_memory_usage(self):
        """Test memory usage under load"""
        # This would test memory consumption
        pass


# Integration Testing
class TestIntegration:
    """Test end-to-end system integration"""
    
    def test_full_pipeline(self):
        """Test complete pipeline from training to inference"""
        # This would test the complete workflow
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])