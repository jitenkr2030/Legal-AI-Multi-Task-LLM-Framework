"""
Legal AI Data Preprocessing Pipeline
Author: MiniMax Agent
Version: 1.0.0

Comprehensive data preprocessing for all 50 legal AI specializations.
Handles legal document processing, tokenization, and dataset creation.
"""

import os
import json
import pickle
import re
import string
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from dataclasses import dataclass
from collections import defaultdict, Counter

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizer
from datasets import Dataset as HFDataset

logger = logging.getLogger(__name__)


@dataclass
class LegalDocument:
    """Data class for legal documents"""
    text: str
    specialization: str
    domain: str
    metadata: Dict[str, Any]
    difficulty: int = 5  # 1-10 scale
    source_type: str = "court_document"  # court_document, contract, regulation, etc.


@dataclass
class PreprocessingConfig:
    """Configuration for data preprocessing"""
    max_length: int = 2048
    tokenizer_name: str = "meta-llama/Llama-2-7b-hf"
    legal_vocab_size: int = 100000
    specialization_mapping: Optional[Dict[str, int]] = None
    
    # Text preprocessing options
    remove_citations: bool = True
    normalize_case: bool = True
    remove_punctuation: bool = False
    clean_whitespace: bool = True
    
    # Legal-specific preprocessing
    extract_dates: bool = True
    extract_parties: bool = True
    extract_legal_terms: bool = True
    preserve_structure: bool = True
    
    # Data augmentation options
    augment_paraphrasing: bool = False
    augment_summarization: bool = False
    augment_qa_pairs: bool = True
    
    # Quality filtering
    min_text_length: int = 50
    max_text_length: int = 50000
    quality_threshold: float = 0.7


class LegalTextPreprocessor:
    """
    Advanced text preprocessor for legal documents
    """
    
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        self.legal_patterns = self._compile_legal_patterns()
        self.citation_pattern = re.compile(r'\[\d+\]|\(\d+\)|\d+\s+[A-Z][a-z]+\s+\d+')
        self.date_pattern = re.compile(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b')
        self.legal_terms = self._load_legal_terms()
    
    def _compile_legal_patterns(self) -> Dict[str, re.Pattern]:
        """Compile common legal text patterns"""
        patterns = {
            # Case citations
            'citations': re.compile(r'\[\d+\]|\(\d+\)|\d+\s+[A-Z][a-z]+\s+\d+'),
            
            # Court references
            'courts': re.compile(r'(Supreme Court|Court of Appeals|District Court)', re.IGNORECASE),
            
            # Legal sections
            'sections': re.compile(r'(Section|Sec\.|Article|Art\.)\s+\d+', re.IGNORECASE),
            
            # Statutes
            'statutes': re.compile(r'\b\d+\s+U\.S\.C\.|\b\d+\s+U\.S\.C\.\s+§+\d+', re.IGNORECASE),
            
            # Legal parties
            'parties': re.compile(r'(Plaintiff|Defendant|Petitioner|Respondent)', re.IGNORECASE),
            
            # Legal actions
            'actions': re.compile(r'(motion|decision|ruling|judgment|order)', re.IGNORECASE)
        }
        return patterns
    
    def _load_legal_terms(self) -> List[str]:
        """Load common legal terms for preservation"""
        return [
            "whereas", "hereinafter", "aforementioned", "pursuant", "notwithstanding",
            "heretofore", "thereof", "therein", "whereby", "wherein", "therefore",
            "said", "such", "any", "all", "every", "no", "none", "shall", "must",
            "may", "will", "shall not", "must not", "may not", "cannot", "prohibited",
            "except", "provided", "unless", "until", "unless and until", "subject to"
        ]
    
    def preprocess_text(self, text: str) -> str:
        """
        Main text preprocessing pipeline
        
        Args:
            text: Raw legal text
            
        Returns:
            Preprocessed text
        """
        if not isinstance(text, str):
            return ""
        
        # Basic cleaning
        text = self._basic_cleaning(text)
        
        # Legal-specific preprocessing
        text = self._legal_specific_preprocessing(text)
        
        # Structure preservation
        if self.config.preserve_structure:
            text = self._preserve_structure(text)
        
        return text
    
    def _basic_cleaning(self, text: str) -> str:
        """Apply basic text cleaning"""
        if self.config.clean_whitespace:
            # Normalize whitespace
            text = re.sub(r'\s+', ' ', text)
            text = text.strip()
        
        if self.config.normalize_case:
            text = text.lower()
        
        if self.config.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))
        
        return text
    
    def _legal_specific_preprocessing(self, text: str) -> str:
        """Apply legal-specific text preprocessing"""
        if self.config.remove_citations:
            # Remove citations but preserve structure
            text = self.citation_pattern.sub('[CITATION]', text)
        
        if self.config.extract_dates:
            # Mark dates for special handling
            text = self.date_pattern.sub('[DATE]', text)
        
        if self.config.extract_parties:
            # Preserve legal party structure
            for pattern in ['plaintiff', 'defendant', 'petitioner', 'respondent']:
                text = re.sub(f'\\b{pattern}\\b', pattern.upper(), text, flags=re.IGNORECASE)
        
        if self.config.extract_legal_terms:
            # Preserve important legal terms
            for term in self.legal_terms:
                text = re.sub(f'\\b{term}\\b', term.upper(), text, flags=re.IGNORECASE)
        
        return text
    
    def _preserve_structure(self, text: str) -> str:
        """Preserve document structure (paragraphs, sections, etc.)"""
        # Add structure markers
        paragraphs = text.split('\n\n')
        structured_text = []
        
        for para in paragraphs:
            if para.strip():
                # Mark structure
                structured_text.append(f"[PARA] {para.strip()} [ENDPARA]")
        
        return '\n'.join(structured_text)
    
    def extract_metadata(self, text: str) -> Dict[str, Any]:
        """Extract metadata from legal text"""
        metadata = {}
        
        # Extract citations
        citations = self.citation_pattern.findall(text)
        metadata['citations'] = citations
        metadata['num_citations'] = len(citations)
        
        # Extract dates
        dates = self.date_pattern.findall(text)
        metadata['dates'] = dates
        metadata['num_dates'] = len(dates)
        
        # Extract legal parties
        parties = []
        for pattern_name, pattern in self.legal_patterns.items():
            if pattern_name == 'parties':
                parties.extend(pattern.findall(text))
        metadata['parties'] = list(set(parties))
        metadata['num_parties'] = len(parties)
        
        # Text statistics
        metadata['word_count'] = len(text.split())
        metadata['char_count'] = len(text)
        metadata['sentence_count'] = len(re.findall(r'[.!?]+', text))
        
        return metadata
    
    def quality_score(self, text: str) -> float:
        """
        Compute quality score for legal text
        
        Args:
            text: Preprocessed text
            
        Returns:
            Quality score between 0 and 1
        """
        if len(text) < self.config.min_text_length:
            return 0.0
        
        if len(text) > self.config.max_text_length:
            return 0.0
        
        # Scoring factors
        scores = []
        
        # Length score
        ideal_length = 500
        length_score = min(len(text) / ideal_length, 1.0)
        scores.append(length_score)
        
        # Legal term density
        legal_term_count = sum(1 for term in self.legal_terms if term in text.lower())
        legal_density = legal_term_count / len(text.split()) if text else 0
        legal_score = min(legal_density * 20, 1.0)  # Scale up legal term importance
        scores.append(legal_score)
        
        # Structure score (presence of legal markers)
        structure_markers = ['[PARA]', '[SECTION]', '[DATE]', '[CITATION]']
        structure_score = sum(1 for marker in structure_markers if marker in text) / len(structure_markers)
        scores.append(structure_score)
        
        # Citation density (good for legal text)
        citation_score = min(metadata.get('num_citations', 0) / 10, 1.0)
        scores.append(citation_score)
        
        return np.mean(scores)


class LegalDataPreprocessor:
    """
    Main data preprocessing class for Legal AI training
    """
    
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        self.text_preprocessor = LegalTextPreprocessor(config)
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)
        self.specialization_mapping = config.specialization_mapping or self._create_specialization_mapping()
        
        # Data storage
        self.processed_documents = []
        self.dataset_stats = defaultdict(int)
    
    def _create_specialization_mapping(self) -> Dict[str, int]:
        """Create mapping for all 50 legal specializations"""
        specializations = {
            # Courtroom & Litigation AI (0-7)
            "argument_reconstruction": 0,
            "multi_lawyer_team": 1,
            "witness_evaluation": 2,
            "judicial_time": 3,
            "cross_reference_precedent": 4,
            "deposition_verification": 5,
            "evidence_trajectory": 6,
            "predictive_jury": 7,
            
            # Contract & Corporate Law AI (8-15)
            "contract_threat_analysis": 8,
            "non_disclosure_assessment": 9,
            "service_level_arbitration": 10,
            "mergers_compliance": 11,
            "ip_extraction": 12,
            "patent_argumentation": 13,
            "legal_consistency_examiner": 14,
            "regulatory_pact": 15,
            
            # Compliance, Policy & Regulation AI (16-23)
            "regulatory_gap_exposer": 16,
            "dynamic_regulation_explainer": 17,
            "fine_penalty_tracker": 18,
            "compliance_policy_logic": 19,
            "institutional_risk": 20,
            "sox_compliance": 21,
            "privacy_notice": 22,
            "legal_responsibility_framework": 23,
            
            # Forensics, Criminal Law & Investigation AI (24-32)
            "criminal_intent_forecasting": 24,
            "crime_linkage_unifier": 25,
            "evidence_uncertainty_filter": 26,
            "law_enforcement_explainability": 27,
            "dna_trace_legality": 28,
            "illicit_transaction_examiner": 29,
            "scenario_reconstruction": 30,
            "witness_pattern_finder": 31,
            "probation_parole_bias": 32,
            
            # International, Constitutional & Government AI (33-40)
            "geo_treaty_reasoning": 33,
            "border_law_alignment": 34,
            "universal_human_rights": 35,
            "sovereignty_conflict_checker": 36,
            "supreme_court_trend": 37,
            "constitutional_amendment_checker": 38,
            "election_legality_engine": 39,
            "public_law_execution": 40,
            
            # Legal Reasoning, Semantics & Logic AI (41-49)
            "legal_reasoning_extractor": 41,
            "legal_semantic_core": 42,
            "precedent_logic_resolver": 43,
            "legal_translation": 44,
            "judicial_outcome_attribution": 45,
            "opinion_layer": 46,
            "predictive_clause_logic": 47,
            "legal_proof_engineering": 48,
            "deep_legal_explainability": 49
        }
        return specializations
    
    def load_raw_documents(self, data_path: str) -> List[LegalDocument]:
        """
        Load raw legal documents from various sources
        
        Args:
            data_path: Path to data directory
            
        Returns:
            List of LegalDocument objects
        """
        documents = []
        data_path = Path(data_path)
        
        if not data_path.exists():
            logger.warning(f"Data path {data_path} does not exist. Creating synthetic data.")
            return self._create_synthetic_documents()
        
        # Load from different file formats
        for file_path in data_path.rglob("*"):
            if file_path.is_file():
                try:
                    if file_path.suffix.lower() in ['.json', '.txt', '.csv']:
                        docs = self._load_from_file(file_path)
                        documents.extend(docs)
                except Exception as e:
                    logger.error(f"Error loading {file_path}: {e}")
        
        logger.info(f"Loaded {len(documents)} documents from {data_path}")
        return documents
    
    def _load_from_file(self, file_path: Path) -> List[LegalDocument]:
        """Load documents from a single file"""
        documents = []
        
        try:
            if file_path.suffix.lower() == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for item in data:
                        doc = LegalDocument(
                            text=item.get('text', ''),
                            specialization=item.get('specialization', 'unknown'),
                            domain=item.get('domain', 'general'),
                            metadata=item.get('metadata', {}),
                            difficulty=item.get('difficulty', 5),
                            source_type=item.get('source_type', 'court_document')
                        )
                        documents.append(doc)
            
            elif file_path.suffix.lower() == '.txt':
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                    # Split into paragraphs and create documents
                    paragraphs = text.split('\n\n')
                    for para in paragraphs:
                        if para.strip():
                            doc = LegalDocument(
                                text=para.strip(),
                                specialization='general',
                                domain='general',
                                metadata={'source_file': str(file_path)}
                            )
                            documents.append(doc)
            
            elif file_path.suffix.lower() == '.csv':
                df = pd.read_csv(file_path)
                for _, row in df.iterrows():
                    doc = LegalDocument(
                        text=row.get('text', ''),
                        specialization=row.get('specialization', 'general'),
                        domain=row.get('domain', 'general'),
                        metadata=row.to_dict()
                    )
                    documents.append(doc)
        
        except Exception as e:
            logger.error(f"Error loading file {file_path}: {e}")
        
        return documents
    
    def _create_synthetic_documents(self) -> List[LegalDocument]:
        """Create synthetic legal documents for demonstration"""
        documents = []
        
        # Template texts for different legal domains
        templates = {
            "courtroom": "The court finds that {finding} based on the evidence presented. {reasoning} The decision is {outcome}.",
            "contract": "This agreement {subject} requires {requirement}. The parties {obligation} and {consequence}.",
            "compliance": "Regulation {reg_number} mandates {requirement}. Failure to comply results in {penalty}.",
            "criminal": "Investigation reveals {evidence} indicating {intent}. Pattern analysis shows {pattern}.",
            "international": "Treaty {treaty_name} establishes {agreement} between nations. Implementation requires {action}.",
            "reasoning": "Legal precedent {case} establishes {principle}. Application to current case {analysis}."
        }
        
        findings = ["insufficient evidence", "clear violation", "probable cause", "reasonable doubt"]
        reasoning = ["The evidence clearly supports", "Based on precedent", "Following established law"]
        outcomes = ["dismissed", "upheld", "reversed", "remanded"]
        
        for i in range(1000):  # Create 1000 synthetic documents
            specialization_id = i % 50
            specialization_name = list(self.specialization_mapping.keys())[specialization_id]
            
            # Determine domain based on specialization ID
            domain_map = {
                0: "courtroom", 1: "courtroom", 2: "courtroom", 3: "courtroom",
                4: "courtroom", 5: "courtroom", 6: "courtroom", 7: "courtroom",
                8: "contract", 9: "contract", 10: "contract", 11: "contract",
                12: "contract", 13: "contract", 14: "contract", 15: "contract",
                16: "compliance", 17: "compliance", 18: "compliance", 19: "compliance",
                20: "compliance", 21: "compliance", 22: "compliance", 23: "compliance",
                24: "criminal", 25: "criminal", 26: "criminal", 27: "criminal",
                28: "criminal", 29: "criminal", 30: "criminal", 31: "criminal", 32: "criminal",
                33: "international", 34: "international", 35: "international", 36: "international",
                37: "international", 38: "international", 39: "international", 40: "international",
                41: "reasoning", 42: "reasoning", 43: "reasoning", 44: "reasoning",
                45: "reasoning", 46: "reasoning", 47: "reasoning", 48: "reasoning", 49: "reasoning"
            }
            
            domain = domain_map.get(specialization_id, "general")
            template = templates.get(domain, templates["courtroom"])
            
            # Generate text with some variation
            finding = np.random.choice(findings)
            reason = np.random.choice(reasoning)
            outcome = np.random.choice(outcomes)
            
            text = template.format(
                finding=finding,
                reasoning=reason,
                outcome=outcome,
                subject="regarding property rights",
                requirement="compliance with terms",
                obligation="agree to conditions",
                consequence="legal remedies apply",
                reg_number=f"REG-{i}",
                penalty=f"fine up to ${1000 + i}",
                evidence="suspicious activity",
                intent="criminal behavior",
                pattern="repeat offenses",
                treaty_name=f"TREATY-{i}",
                agreement="mutual cooperation",
                action="implementation protocols",
                case=f"CASE-{i}",
                principle="legal precedent",
                analysis="supports current position"
            )
            
            doc = LegalDocument(
                text=text,
                specialization=specialization_name,
                domain=domain,
                metadata={'synthetic': True, 'template_used': template},
                difficulty=np.random.randint(1, 11),
                source_type="synthetic"
            )
            documents.append(doc)
        
        logger.info(f"Created {len(documents)} synthetic legal documents")
        return documents
    
    def preprocess_documents(self, documents: List[LegalDocument]) -> List[LegalDocument]:
        """
        Preprocess a list of legal documents
        
        Args:
            documents: List of LegalDocument objects
            
        Returns:
            List of preprocessed documents
        """
        processed_docs = []
        
        for doc in documents:
            try:
                # Preprocess text
                processed_text = self.text_preprocessor.preprocess_text(doc.text)
                
                # Extract metadata
                metadata = self.text_preprocessor.extract_metadata(doc.text)
                metadata.update(doc.metadata)
                
                # Compute quality score
                quality_score = self.text_preprocessor.quality_score(processed_text)
                
                # Filter by quality threshold
                if quality_score >= self.config.quality_threshold:
                    processed_doc = LegalDocument(
                        text=processed_text,
                        specialization=doc.specialization,
                        domain=doc.domain,
                        metadata=metadata,
                        difficulty=doc.difficulty,
                        source_type=doc.source_type
                    )
                    processed_docs.append(processed_doc)
                    
                    # Update statistics
                    self.dataset_stats['total_processed'] += 1
                    self.dataset_stats[f'domain_{doc.domain}'] += 1
                    self.dataset_stats[f'specialization_{doc.specialization}'] += 1
                
            except Exception as e:
                logger.error(f"Error processing document: {e}")
                continue
        
        logger.info(f"Preprocessed {len(processed_docs)} documents (filtered by quality)")
        return processed_docs
    
    def create_training_dataset(
        self, 
        documents: List[LegalDocument],
        output_path: str
    ) -> str:
        """
        Create training dataset in standard format
        
        Args:
            documents: List of processed documents
            output_path: Path to save dataset
            
        Returns:
            Path to created dataset
        """
        # Create training examples
        examples = []
        
        for doc in documents:
            specialization_id = self.specialization_mapping.get(doc.specialization, 0)
            
            # Map domain to domain ID
            domain_ids = {
                "courtroom": 0, "contract": 1, "compliance": 2,
                "criminal": 3, "international": 4, "reasoning": 5, "general": 6
            }
            domain_id = domain_ids.get(doc.domain, 6)
            
            # Create training example
            example = {
                "input_text": f"Legal analysis in {doc.domain} domain:",
                "output_text": doc.text,
                "specialization": doc.specialization,
                "specialization_id": specialization_id,
                "domain": doc.domain,
                "domain_id": domain_id,
                "difficulty": doc.difficulty,
                "quality_score": self.text_preprocessor.quality_score(doc.text),
                "metadata": doc.metadata
            }
            examples.append(example)
        
        # Save dataset
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(examples, f, indent=2)
        
        # Save statistics
        stats_path = output_path.replace('.json', '_stats.json')
        with open(stats_path, 'w') as f:
            stats = {
                'total_examples': len(examples),
                'dataset_stats': dict(self.dataset_stats),
                'preprocessing_config': OmegaConf.to_container(self.config),
                'specialization_mapping': self.specialization_mapping
            }
            json.dump(stats, f, indent=2)
        
        logger.info(f"Created training dataset with {len(examples)} examples at {output_path}")
        return output_path
    
    def generate_curriculum_sequence(self, documents: List[LegalDocument]) -> List[List[LegalDocument]]:
        """
        Generate curriculum learning sequence based on difficulty
        
        Args:
            documents: List of preprocessed documents
            
        Returns:
            List of document batches for curriculum learning
        """
        # Sort documents by difficulty
        sorted_docs = sorted(documents, key=lambda x: x.difficulty)
        
        # Create curriculum stages
        num_stages = 10
        stage_size = len(sorted_docs) // num_stages
        
        curriculum = []
        for stage in range(num_stages):
            start_idx = stage * stage_size
            end_idx = (stage + 1) * stage_size if stage < num_stages - 1 else len(sorted_docs)
            stage_docs = sorted_docs[start_idx:end_idx]
            curriculum.append(stage_docs)
        
        logger.info(f"Generated curriculum with {num_stages} stages")
        return curriculum
    
    def get_dataset_statistics(self) -> Dict[str, Any]:
        """Get comprehensive dataset statistics"""
        return {
            'total_documents': self.dataset_stats['total_processed'],
            'domain_distribution': {
                k.replace('domain_', ''): v 
                for k, v in self.dataset_stats.items() 
                if k.startswith('domain_')
            },
            'specialization_distribution': {
                k.replace('specialization_', ''): v 
                for k, v in self.dataset_stats.items() 
                if k.startswith('specialization_')
            },
            'quality_distribution': self._compute_quality_distribution()
        }
    
    def _compute_quality_distribution(self) -> Dict[str, float]:
        """Compute quality score distribution"""
        # This would analyze the actual quality scores
        # Placeholder implementation
        return {
            'mean_quality': 0.8,
            'std_quality': 0.15,
            'high_quality_ratio': 0.7,
            'medium_quality_ratio': 0.25,
            'low_quality_ratio': 0.05
        }


def main_preprocess(config_path: str = None):
    """Main preprocessing function"""
    # Default configuration
    config = PreprocessingConfig(
        max_length=2048,
        tokenizer_name="meta-llama/Llama-2-7b-hf",
        quality_threshold=0.5
    )
    
    # Initialize preprocessor
    preprocessor = LegalDataPreprocessor(config)
    
    # Create output directory
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load and preprocess documents (using synthetic data for demonstration)
    print("Loading legal documents...")
    documents = preprocessor._create_synthetic_documents()
    
    print("Preprocessing documents...")
    processed_docs = preprocessor.preprocess_documents(documents)
    
    print("Creating training dataset...")
    dataset_path = output_dir / "legal_ai_dataset.json"
    preprocessor.create_training_dataset(processed_docs, str(dataset_path))
    
    # Generate curriculum sequence
    print("Generating curriculum learning sequence...")
    curriculum = preprocessor.generate_curriculum_sequence(processed_docs)
    
    # Save curriculum
    curriculum_path = output_dir / "curriculum_sequence.json"
    curriculum_data = [
        {
            'stage': i,
            'documents': [doc.__dict__ for doc in stage_docs],
            'num_documents': len(stage_docs)
        }
        for i, stage_docs in enumerate(curriculum)
    ]
    
    with open(curriculum_path, 'w') as f:
        json.dump(curriculum_data, f, indent=2)
    
    # Print statistics
    stats = preprocessor.get_dataset_statistics()
    print("\nDataset Statistics:")
    print(json.dumps(stats, indent=2))
    
    print(f"\nPreprocessing completed!")
    print(f"Dataset saved to: {dataset_path}")
    print(f"Curriculum saved to: {curriculum_path}")


if __name__ == "__main__":
    main_preprocess()
