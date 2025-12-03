"""
Legal AI Multi-Task Training Framework
Author: MiniMax Agent
Version: 1.0.0

Comprehensive training framework for Legal AI models across all 50 specializations.
Supports distributed training, curriculum learning, and multi-task optimization.
"""

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import os
import json
import logging
from datetime import datetime
import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
import wandb

from .base_architecture import (
    LegalAIMultiTaskModel, 
    LegalAIConfig, 
    create_legal_ai_model
)
from ..data.preprocessing import LegalDataPreprocessor
from ..evaluation.legal_benchmarks import LegalBenchmarkEvaluator

logger = logging.getLogger(__name__)


class LegalAIDataset(Dataset):
    """
    Dataset class for Legal AI training data across all 50 specializations
    """
    
    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 2048,
        specialization_mapping: Optional[Dict[str, int]] = None
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = self._load_and_preprocess_data(data_path)
        self.specialization_mapping = specialization_mapping or self._create_default_mapping()
        
    def _load_and_preprocess_data(self, data_path: str) -> List[Dict]:
        """Load and preprocess training data"""
        # Placeholder - implement actual data loading
        # This would load from legal databases, court documents, etc.
        data = []
        
        # Generate synthetic data for demonstration
        for i in range(10000):  # Sample size
            item = {
                "input_text": f"Legal analysis text {i}",
                "output_text": f"Legal reasoning {i}",
                "specialization": i % 50,  # Distribute across all specializations
                "domain": (i % 50) // 8,  # Map to 6 main domains
                "difficulty": i % 10 + 1  # Difficulty level 1-10
            }
            data.append(item)
        
        return data
    
    def _create_default_mapping(self) -> Dict[str, int]:
        """Create mapping from specialization names to IDs"""
        specializations = [
            # Courtroom & Litigation AI
            "argument_reconstruction", "multi_lawyer_team", "witness_evaluation",
            "judicial_time", "cross_reference_precedent", "deposition_verification",
            "evidence_trajectory", "predictive_jury",
            
            # Contract & Corporate Law AI
            "contract_threat_analysis", "non_disclosure_assessment", "service_level_arbitration",
            "mergers_compliance", "ip_extraction", "patent_argumentation",
            "legal_consistency_examiner", "regulatory_pact",
            
            # Compliance, Policy & Regulation AI
            "regulatory_gap_exposer", "dynamic_regulation_explainer", "fine_penalty_tracker",
            "compliance_policy_logic", "institutional_risk", "sox_compliance",
            "privacy_notice", "legal_responsibility_framework",
            
            # Forensics, Criminal Law & Investigation AI
            "criminal_intent_forecasting", "crime_linkage_unifier", "evidence_uncertainty_filter",
            "law_enforcement_explainability", "dna_trace_legality", "illicit_transaction_examiner",
            "scenario_reconstruction", "witness_pattern_finder", "probation_parole_bias",
            
            # International, Constitutional & Government AI
            "geo_treaty_reasoning", "border_law_alignment", "universal_human_rights",
            "sovereignty_conflict_checker", "supreme_court_trend", "constitutional_amendment_checker",
            "election_legality_engine", "public_law_execution",
            
            # Legal Reasoning, Semantics & Logic AI
            "legal_reasoning_extractor", "legal_semantic_core", "precedent_logic_resolver",
            "legal_translation", "judicial_outcome_attribution", "opinion_layer",
            "predictive_clause_logic", "legal_proof_engineering", "deep_legal_explainability"
        ]
        
        return {spec: i for i, spec in enumerate(specializations)}
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        
        # Tokenize input and output texts
        input_encodings = self.tokenizer(
            item["input_text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length // 2,
            return_tensors="pt"
        )
        
        output_encodings = self.tokenizer(
            item["output_text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length // 2,
            return_tensors="pt"
        )
        
        # Combine input and output for causal LM training
        input_ids = torch.cat([
            input_encodings["input_ids"].squeeze(),
            output_encodings["input_ids"].squeeze()
        ], dim=0)
        
        attention_mask = torch.cat([
            input_encodings["attention_mask"].squeeze(),
            output_encodings["attention_mask"].squeeze()
        ], dim=0)
        
        # Labels for language modeling (shifted)
        labels = torch.cat([
            torch.full_like(input_encodings["input_ids"].squeeze(), -100),  # Ignore input tokens
            output_encodings["input_ids"].squeeze()  # Predict output tokens
        ], dim=0)
        
        # Truncate or pad to max_length
        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
            attention_mask = attention_mask[:self.max_length]
            labels = labels[:self.max_length]
        elif len(input_ids) < self.max_length:
            pad_length = self.max_length - len(input_ids)
            input_ids = torch.cat([input_ids, torch.zeros(pad_length, dtype=torch.long)])
            attention_mask = torch.cat([attention_mask, torch.zeros(pad_length, dtype=torch.long)])
            labels = torch.cat([labels, torch.full((pad_length,), -100, dtype=torch.long)])
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "task_ids": torch.tensor(item["specialization"], dtype=torch.long),
            "domain_ids": torch.tensor(item["domain"], dtype=torch.long),
            "difficulty": torch.tensor(item["difficulty"], dtype=torch.long)
        }


class LegalAIMultiTaskTrainer:
    """
    Multi-task trainer for Legal AI models
    """
    
    def __init__(
        self,
        model: LegalAIMultiTaskModel,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        config: DictConfig = None,
        device: torch.device = None,
        local_rank: int = 0,
        world_size: int = 1
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.local_rank = local_rank
        self.world_size = world_size
        self.config = config or OmegaConf.create({})
        
        # Training configuration
        self.max_epochs = getattr(self.config, "max_epochs", 10)
        self.max_steps = getattr(self.config, "max_steps", 100000)
        self.eval_steps = getattr(self.config, "eval_steps", 1000)
        self.save_steps = getattr(self.config, "save_steps", 5000)
        self.log_steps = getattr(self.config, "log_steps", 100)
        self.warmup_steps = getattr(self.config, "warmup_steps", 2000)
        self.clip_max_norm = getattr(self.config, "clip_max_norm", 1.0)
        
        # Initialize optimizer and scheduler
        if optimizer is None:
            self.optimizer = self._create_optimizer()
        else:
            self.optimizer = optimizer
            
        if scheduler is None:
            self.scheduler = self._create_scheduler()
        else:
            self.scheduler = scheduler
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_metric = float('inf')
        
        # Logging
        self.writer = SummaryWriter() if local_rank == 0 else None
        if local_rank == 0:
            wandb.init(
                project="legal-ai-llm",
                config=OmegaConf.to_container(self.config),
                reinit=True
            )
        
        # Distributed training setup
        if world_size > 1:
            self.model = DDP(
                self.model,
                device_ids=[local_rank],
                output_device=local_rank
            )
        
        logger.info(f"Initialized Legal AI Multi-Task Trainer")
        logger.info(f"Device: {self.device}")
        logger.info(f"World size: {world_size}")
        logger.info(f"Local rank: {local_rank}")
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer for training"""
        # Different learning rates for different parameter groups
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                "weight_decay": 0.01,
            },
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        
        return torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=getattr(self.config, "learning_rate", 1e-4),
            betas=(0.9, 0.999),
            eps=1e-8
        )
    
    def _create_scheduler(self) -> torch.optim.lr_scheduler._LRScheduler:
        """Create learning rate scheduler"""
        def lr_lambda(step: int) -> float:
            if step < self.warmup_steps:
                return step / self.warmup_steps
            else:
                # Cosine decay
                progress = (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
                return 0.5 * (1 + np.cos(np.pi * progress))
        
        return torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda
        )
    
    def train(self) -> Dict[str, float]:
        """
        Main training loop for Legal AI multi-task model
        """
        logger.info("Starting Legal AI Multi-Task Training")
        logger.info(f"Max epochs: {self.max_epochs}")
        logger.info(f"Max steps: {self.max_steps}")
        
        # Training metrics
        training_metrics = {
            "total_loss": 0.0,
            "lm_loss": 0.0,
            "domain_loss": 0.0,
            "learning_rate": 0.0
        }
        
        # Initialize curriculum learning
        curriculum_stage = 0
        
        for epoch in range(self.max_epochs):
            self.epoch = epoch
            epoch_loss = 0.0
            
            # Update curriculum stage for progressive difficulty
            if hasattr(self.config, "curriculum_learning") and self.config.curriculum_learning:
                curriculum_stage = min(epoch * 2, 10)  # Progress curriculum
            
            # Training epoch
            self.model.train()
            progress_bar = tqdm(
                self.train_dataloader,
                desc=f"Epoch {epoch+1}/{self.max_epochs}",
                disable=self.local_rank != 0
            )
            
            for step, batch in enumerate(progress_bar):
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    task_ids=batch["task_ids"],
                    domain_ids=batch["domain_ids"],
                    curriculum_stage=curriculum_stage
                )
                
                loss = outputs["loss"]
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping
                if self.clip_max_norm > 0:
                    if self.world_size > 1:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), 
                            self.clip_max_norm
                        )
                    else:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), 
                            self.clip_max_norm
                        )
                
                # Optimizer step
                self.optimizer.step()
                self.scheduler.step()
                
                # Update metrics
                self.global_step += 1
                epoch_loss += loss.item()
                training_metrics["total_loss"] += loss.item()
                training_metrics["learning_rate"] = self.scheduler.get_last_lr()[0]
                
                # Log progress
                if self.global_step % self.log_steps == 0 and self.local_rank == 0:
                    avg_loss = training_metrics["total_loss"] / self.log_steps
                    progress_bar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "lr": f"{training_metrics['learning_rate']:.2e}",
                        "step": self.global_step
                    })
                    
                    # TensorBoard logging
                    if self.writer:
                        self.writer.add_scalar("Loss/Train", avg_loss, self.global_step)
                        self.writer.add_scalar("Learning_Rate", training_metrics["learning_rate"], self.global_step)
                    
                    # WandB logging
                    if self.local_rank == 0:
                        wandb.log({
                            "train_loss": avg_loss,
                            "learning_rate": training_metrics["learning_rate"],
                            "epoch": epoch,
                            "step": self.global_step
                        })
                    
                    training_metrics["total_loss"] = 0.0
                
                # Evaluation
                if self.global_step % self.eval_steps == 0 and self.val_dataloader is not None:
                    eval_metrics = self.evaluate()
                    if self.local_rank == 0:
                        logger.info(f"Evaluation at step {self.global_step}: {eval_metrics}")
                        
                        if self.writer:
                            for metric, value in eval_metrics.items():
                                self.writer.add_scalar(f"Eval/{metric}", value, self.global_step)
                        
                        if self.local_rank == 0:
                            wandb.log({f"eval_{k}": v for k, v in eval_metrics.items()})
                
                # Save checkpoint
                if self.global_step % self.save_steps == 0 and self.local_rank == 0:
                    self.save_checkpoint()
                
                # Early stopping
                if self.global_step >= self.max_steps:
                    break
            
            # End of epoch
            avg_epoch_loss = epoch_loss / len(self.train_dataloader)
            logger.info(f"Epoch {epoch+1} completed. Average loss: {avg_epoch_loss:.4f}")
            
            if self.global_step >= self.max_steps:
                break
        
        # Final evaluation
        if self.val_dataloader is not None:
            final_metrics = self.evaluate()
            logger.info(f"Final evaluation metrics: {final_metrics}")
        
        # Cleanup
        if self.writer:
            self.writer.close()
        if self.local_rank == 0:
            wandb.finish()
        
        return training_metrics
    
    def evaluate(self) -> Dict[str, float]:
        """Evaluate model on validation set"""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        
        evaluator = LegalBenchmarkEvaluator(self.device)
        
        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Evaluating", disable=self.local_rank != 0):
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    task_ids=batch["task_ids"],
                    domain_ids=batch["domain_ids"]
                )
                
                total_loss += outputs["loss"].item() * batch["input_ids"].size(0)
                total_samples += batch["input_ids"].size(0)
        
        avg_loss = total_loss / total_samples
        
        # Compute additional metrics using evaluator
        benchmark_metrics = evaluator.evaluate_model(self.model, self.val_dataloader)
        
        metrics = {
            "eval_loss": avg_loss,
            "perplexity": np.exp(avg_loss),
            **benchmark_metrics
        }
        
        # Save best model
        if avg_loss < self.best_metric:
            self.best_metric = avg_loss
            self.save_checkpoint(is_best=True)
        
        return metrics
    
    def save_checkpoint(self, is_best: bool = False):
        """Save training checkpoint"""
        checkpoint = {
            "model_state_dict": (
                self.model.module.state_dict() if self.world_size > 1
                else self.model.state_dict()
            ),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "epoch": self.epoch,
            "best_metric": self.best_metric,
            "config": OmegaConf.to_container(self.config)
        }
        
        # Save regular checkpoint
        checkpoint_path = f"checkpoint_step_{self.global_step}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model to {best_path}")
        
        if self.local_rank == 0:
            logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        if self.world_size > 1:
            self.model.module.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.epoch = checkpoint["epoch"]
        self.best_metric = checkpoint["best_metric"]
        
        logger.info(f"Loaded checkpoint from {checkpoint_path}")


@hydra.main(config_path="../config", config_name="train_config")
def main_train(config: DictConfig):
    """Main training function"""
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Setup distributed training
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    
    # Setup device
    device = torch.device(f"cuda:{local_rank}")
    
    # Create model
    model_size = config.model.get("size", "7b")
    model = create_legal_ai_model(
        model_size=model_size,
        num_specializations=config.model.get("num_specializations", 50)
    )
    model.to(device)
    
    # Create tokenizer (placeholder - would use actual tokenizer)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create datasets
    train_dataset = LegalAIDataset(
        data_path=config.data.train_path,
        tokenizer=tokenizer,
        max_length=config.data.max_length
    )
    
    val_dataset = None
    if config.data.val_path:
        val_dataset = LegalAIDataset(
            data_path=config.data.val_path,
            tokenizer=tokenizer,
            max_length=config.data.max_length
        )
    
    # Create data loaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=True
    )
    
    val_dataloader = None
    if val_dataset:
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=config.training.num_workers,
            pin_memory=True
        )
    
    # Create trainer
    trainer = LegalAIMultiTaskTrainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        device=device,
        local_rank=local_rank,
        world_size=world_size
    )
    
    # Start training
    logger.info("Starting Legal AI Multi-Task Training")
    metrics = trainer.train()
    logger.info("Training completed successfully!")
    
    # Cleanup distributed training
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main_train()
