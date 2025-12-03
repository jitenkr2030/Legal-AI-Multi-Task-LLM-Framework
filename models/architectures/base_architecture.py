"""
Legal AI Multi-Task LLM Base Architecture
Author: MiniMax Agent
Version: 1.0.0

This module defines the base architecture for the Legal AI multi-task language models.
Supports all 50 legal specializations with unified multi-task learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    AutoConfig,
    PretrainedConfig
)
from typing import Dict, List, Optional, Tuple, Union
import logging

logger = logging.getLogger(__name__)


class LegalAIConfig(PretrainedConfig):
    """
    Configuration class for Legal AI Multi-Task LLM
    """
    model_type = "legal_ai_llm"
    
    def __init__(
        self,
        # Base transformer parameters
        vocab_size=50257,
        max_position_embeddings=4096,
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        intermediate_size=11008,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        initializer_range=0.02,
        layer_norm_epsilon=1e-6,
        pad_token_id=0,
        
        # Legal AI specific parameters
        num_legal_specializations=50,
        specialization_head_dim=256,
        shared_expert_dim=512,
        num_task_specific_layers=4,
        legal_vocab_size=100000,  # Extended vocabulary for legal terms
        
        # Multi-task learning parameters
        task_dropout=0.1,
        specialization_weight=1.0,
        curriculum_learning=True,
        progressive_difficulty=True,
        
        # Training parameters
        learning_rate_scheduler=True,
        warmup_steps=2000,
        max_steps=100000,
        save_steps=10000,
        
        **kwargs
    ):
        super().__init__(**kwargs)
        
        # Base transformer configuration
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.initializer_range = initializer_range
        self.layer_norm_epsilon = layer_norm_epsilon
        self.pad_token_id = pad_token_id
        
        # Legal AI specific configuration
        self.num_legal_specializations = num_legal_specializations
        self.specialization_head_dim = specialization_head_dim
        self.shared_expert_dim = shared_expert_dim
        self.num_task_specific_layers = num_task_specific_layers
        self.legal_vocab_size = legal_vocab_size
        
        # Multi-task learning configuration
        self.task_dropout = task_dropout
        self.specialization_weight = specialization_weight
        self.curriculum_learning = curriculum_learning
        self.progressive_difficulty = progressive_difficulty
        
        # Training configuration
        self.learning_rate_scheduler = learning_rate_scheduler
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.save_steps = save_steps


class LegalMultiTaskHead(nn.Module):
    """
    Multi-task head for all 50 legal specializations
    """
    def __init__(self, config: LegalAIConfig):
        super().__init__()
        self.config = config
        self.num_specializations = config.num_legal_specializations
        self.specialization_dim = config.specialization_head_dim
        
        # Shared representation for all specializations
        self.shared_projection = nn.Linear(
            config.hidden_size, 
            self.specialization_dim
        )
        
        # Specialization-specific heads
        self.specialization_heads = nn.ModuleList([
            nn.Linear(self.specialization_dim, config.vocab_size)
            for _ in range(self.num_specializations)
        ])
        
        # Task selection mechanism
        self.task_selector = nn.MultiheadAttention(
            embed_dim=self.specialization_dim,
            num_heads=8,
            dropout=config.task_dropout,
            batch_first=True
        )
        
        # Legal domain classification head
        self.domain_classifier = nn.Linear(
            self.specialization_dim, 
            6  # 6 main legal domains
        )
        
        self.dropout = nn.Dropout(config.task_dropout)
        self.layer_norm = nn.LayerNorm(self.specialization_dim)
        
    def forward(
        self, 
        hidden_states: torch.Tensor,
        task_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for multi-task head
        
        Args:
            hidden_states: Shape [batch_size, seq_len, hidden_size]
            task_ids: Shape [batch_size] - Task specialization IDs
            attention_mask: Shape [batch_size, seq_len]
            
        Returns:
            logits: Shape [batch_size, seq_len, vocab_size]
            domain_logits: Shape [batch_size, num_domains]
            task_attention: Shape [batch_size, seq_len, specialization_dim]
        """
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project to shared specialization dimension
        shared_repr = self.shared_projection(hidden_states)
        shared_repr = self.layer_norm(shared_repr)
        shared_repr = self.dropout(shared_repr)
        
        # Apply task-aware attention if task_ids provided
        if task_ids is not None:
            # Create task embeddings
            task_embeddings = self._get_task_embeddings(task_ids)
            
            # Apply cross-attention between sequence and task embeddings
            task_attention, _ = self.task_selector(
                shared_repr, task_embeddings, task_embeddings
            )
        else:
            task_attention = shared_repr
        
        # Compute domain classification
        domain_pooled = task_attention.mean(dim=1)  # Global average pooling
        domain_logits = self.domain_classifier(domain_pooled)
        
        # Generate specialization-specific outputs
        logits = torch.zeros(
            batch_size, seq_len, self.config.vocab_size,
            device=hidden_states.device,
            dtype=hidden_states.dtype
        )
        
        # Apply task-specific heads based on task_ids
        for i in range(batch_size):
            if task_ids is not None:
                specialization_id = task_ids[i]
                task_output = self.specialization_heads[specialization_id](
                    task_attention[i]
                )
                logits[i] = task_output
            else:
                # Average across all specialization heads
                task_outputs = [
                    head(task_attention[i]) for head in self.specialization_heads
                ]
                logits[i] = torch.mean(torch.stack(task_outputs), dim=0)
        
        return logits, domain_logits, task_attention
    
    def _get_task_embeddings(self, task_ids: torch.Tensor) -> torch.Tensor:
        """Get task embeddings for cross-attention"""
        # Create embeddings for each task specialization
        task_embeddings = []
        for task_id in task_ids:
            # Simple embedding lookup - can be enhanced with learned embeddings
            task_embed = torch.zeros(
                1, 1, self.specialization_dim,
                device=task_ids.device
            )
            # Fill with task-specific pattern
            task_embed[0, 0, task_id % self.specialization_dim] = 1.0
            task_embeddings.append(task_embed)
        
        return torch.cat(task_embeddings, dim=0)


class LegalAIMultiTaskModel(nn.Module):
    """
    Main Legal AI Multi-Task Language Model
    Supports all 50 legal specializations with unified training
    """
    
    def __init__(self, config: LegalAIConfig):
        super().__init__()
        self.config = config
        
        # Base transformer backbone (using LLaMA-style architecture)
        self.transformer = AutoModelForCausalLM.from_config(config)
        
        # Replace the language model head with our multi-task head
        self.lm_head = LegalMultiTaskHead(config)
        
        # Legal knowledge injection modules
        self.legal_knowledge_injector = LegalKnowledgeInjector(config)
        
        # Curriculum learning controller
        self.curriculum_controller = CurriculumLearningController(config)
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"Initialized LegalAI Multi-Task Model with {config.num_legal_specializations} specializations")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        domain_ids: Optional[torch.Tensor] = None,
        curriculum_stage: Optional[int] = None,
        return_dict: bool = True,
        **kwargs
    ) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Forward pass through the model
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            labels: Target labels for language modeling [batch_size, seq_len]
            task_ids: Legal specialization IDs [batch_size]
            domain_ids: Legal domain IDs [batch_size]
            curriculum_stage: Current curriculum learning stage
            return_dict: Whether to return dict or tuple
            
        Returns:
            Model outputs with loss computation if labels provided
        """
        # Get base transformer outputs
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=return_dict,
            **kwargs
        )
        
        hidden_states = transformer_outputs.last_hidden_state
        
        # Inject legal knowledge
        if self.config.curriculum_learning and curriculum_stage is not None:
            legal_knowledge = self.legal_knowledge_injector(
                hidden_states, curriculum_stage
            )
            hidden_states = hidden_states + legal_knowledge
        
        # Apply curriculum learning if enabled
        if self.config.progressive_difficulty and curriculum_stage is not None:
            hidden_states = self.curriculum_controller(
                hidden_states, curriculum_stage
            )
        
        # Multi-task head forward pass
        logits, domain_logits, task_attention = self.lm_head(
            hidden_states, task_ids, attention_mask
        )
        
        # Calculate losses if labels provided
        total_loss = None
        if labels is not None:
            # Language modeling loss
            lm_loss = self._compute_language_modeling_loss(logits, labels)
            
            # Domain classification loss
            domain_loss = torch.tensor(0.0, device=logits.device)
            if domain_ids is not None:
                domain_loss = F.cross_entropy(domain_logits, domain_ids)
            
            # Combine losses with weights
            total_loss = (
                lm_loss + 
                self.config.specialization_weight * domain_loss
            )
        
        if return_dict:
            outputs = {
                "logits": logits,
                "domain_logits": domain_logits,
                "task_attention": task_attention,
                "hidden_states": hidden_states,
            }
            
            if total_loss is not None:
                outputs["loss"] = total_loss
            
            return outputs
        else:
            return (logits,) + (total_loss,) if total_loss is not None else (logits,)
    
    def _compute_language_modeling_loss(
        self, 
        logits: torch.Tensor, 
        labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute language modeling loss"""
        # Shift labels for causal language modeling
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        # Flatten tokens
        loss_fct = CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, self.config.vocab_size),
            shift_labels.view(-1)
        )
        
        return loss
    
    def _init_weights(self):
        """Initialize model weights"""
        # Initialize multi-task head weights
        for module in self.lm_head.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(
                    module.weight, 
                    mean=0.0, 
                    std=self.config.initializer_range
                )
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
        
        # Initialize legal knowledge injector
        for module in self.legal_knowledge_injector.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=self.config.initializer_range
                )


class LegalKnowledgeInjector(nn.Module):
    """
    Module for injecting legal domain knowledge during training
    """
    def __init__(self, config: LegalAIConfig):
        super().__init__()
        self.config = config
        
        # Legal knowledge embeddings
        self.legal_concept_embeddings = nn.Embedding(
            config.legal_vocab_size,
            config.hidden_size
        )
        
        # Knowledge injection layers
        self.injection_layers = nn.ModuleList([
            nn.Linear(config.hidden_size, config.hidden_size)
            for _ in range(config.num_task_specific_layers)
        ])
        
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(0.1)
        
    def forward(
        self, 
        hidden_states: torch.Tensor, 
        curriculum_stage: int
    ) -> torch.Tensor:
        """
        Inject legal knowledge based on curriculum stage
        """
        # Extract curriculum-relevant legal concepts
        legal_concepts = self._get_curriculum_concepts(curriculum_stage)
        
        # Inject knowledge into hidden states
        injected_knowledge = torch.zeros_like(hidden_states)
        for i, layer in enumerate(self.injection_layers):
            if i < len(legal_concepts):
                concept_embedding = legal_concepts[i:i+1, i:i+1, :]
                injected = layer(concept_embedding)
                injected_knowledge += injected
        
        injected_knowledge = self.layer_norm(injected_knowledge)
        injected_knowledge = self.dropout(injected_knowledge)
        
        return injected_knowledge
    
    def _get_curriculum_concepts(self, stage: int) -> torch.Tensor:
        """Get legal concepts relevant to current curriculum stage"""
        # Simplified concept selection - can be enhanced
        concept_size = min(stage * 100, self.config.legal_vocab_size)
        concepts = torch.randn(1, concept_size, self.config.hidden_size)
        return concepts


class CurriculumLearningController(nn.Module):
    """
    Controls progressive difficulty in curriculum learning
    """
    def __init__(self, config: LegalAIConfig):
        super().__init__()
        self.config = config
        self.difficulty_weights = nn.Parameter(
            torch.ones(config.num_legal_specializations)
        )
        
    def forward(
        self, 
        hidden_states: torch.Tensor, 
        stage: int
    ) -> torch.Tensor:
        """
        Apply curriculum-based transformations
        """
        # Calculate difficulty scaling based on stage
        difficulty_factor = min(stage / 10.0, 1.0)  # Normalize to [0, 1]
        
        # Apply difficulty-based scaling
        scaled_hidden = hidden_states * difficulty_factor
        
        return scaled_hidden


# Model factory functions
def create_legal_ai_model(
    model_size: str = "7b",
    num_specializations: int = 50,
    **kwargs
) -> LegalAIMultiTaskModel:
    """
    Factory function to create Legal AI models of different sizes
    
    Args:
        model_size: Model size ("7b", "13b", "70b")
        num_specializations: Number of legal specializations
        **kwargs: Additional model configuration parameters
        
    Returns:
        Initialized Legal AI model
    """
    size_configs = {
        "7b": {
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "intermediate_size": 11008,
        },
        "13b": {
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "num_attention_heads": 40,
            "intermediate_size": 13824,
        },
        "70b": {
            "hidden_size": 8192,
            "num_hidden_layers": 80,
            "num_attention_heads": 64,
            "intermediate_size": 28672,
        }
    }
    
    if model_size not in size_configs:
        raise ValueError(f"Unsupported model size: {model_size}. Choose from {list(size_configs.keys())}")
    
    # Get base configuration
    config = LegalAIConfig(
        num_specializations=num_specializations,
        **size_configs[model_size],
        **kwargs
    )
    
    # Create and return model
    model = LegalAIMultiTaskModel(config)
    logger.info(f"Created Legal AI model with size: {model_size}")
    
    return model


if __name__ == "__main__":
    # Example usage
    print("Legal AI Multi-Task LLM Base Architecture")
    print("=" * 50)
    
    # Test model creation
    model_7b = create_legal_ai_model("7b", num_specializations=50)
    model_13b = create_legal_ai_model("13b", num_specializations=50)
    model_70b = create_legal_ai_model("70b", num_specializations=50)
    
    # Print model parameters
    print(f"7B Model parameters: {sum(p.numel() for p in model_7b.parameters()):,}")
    print(f"13B Model parameters: {sum(p.numel() for p in model_13b.parameters()):,}")
    print(f"70B Model parameters: {sum(p.numel() for p in model_70b.parameters()):,}")
    
    # Test forward pass
    import torch
    
    batch_size, seq_len = 2, 128
    input_ids = torch.randint(0, 50257, (batch_size, seq_len))
    task_ids = torch.randint(0, 50, (batch_size,))
    domain_ids = torch.randint(0, 6, (batch_size,))
    
    outputs = model_7b(
        input_ids=input_ids,
        task_ids=task_ids,
        domain_ids=domain_ids,
        curriculum_stage=5
    )
    
    print(f"\nOutput shape: {outputs['logits'].shape}")
    print(f"Domain logits shape: {outputs['domain_logits'].shape}")
    print("✅ Base architecture test completed successfully!")
