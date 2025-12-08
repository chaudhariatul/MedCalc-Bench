# AWS Bedrock Amazon Nova Models - Medical Evaluation Framework

## Executive Summary

This document outlines a comprehensive evaluation framework for AWS Bedrock-hosted Amazon Nova models using six medical evaluation datasets. The framework provides modular Python scripts, Jupyter notebooks, and documentation to enable systematic benchmarking of Nova model family (Micro, Lite, Pro, Premier) on medical AI tasks.

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Dataset Analysis](#dataset-analysis)
4. [Amazon Nova Model Family](#amazon-nova-model-family)
5. [Implementation Plan](#implementation-plan)
6. [Directory Structure](#directory-structure)
7. [Core Components](#core-components)
8. [Dataset Adapters](#dataset-adapters)
9. [AWS Bedrock Integration](#aws-bedrock-integration)
10. [Configuration Management](#configuration-management)
11. [Evaluation Metrics](#evaluation-metrics)
12. [Usage Examples](#usage-examples)
13. [Development Roadmap](#development-roadmap)

## Overview

### Objectives

- Create a unified evaluation framework for Amazon Nova models on medical datasets
- Support all Nova model variants (Micro, Lite, Pro, Premier)
- Integrate six diverse medical evaluation datasets
- Provide modular, extensible architecture
- Enable reproducible benchmarking with configurable parameters
- Generate comprehensive evaluation reports with visualizations

### Key Features

- **Multi-Model Support**: Seamless evaluation across Nova Micro, Lite, Pro, and Premier
- **Multi-Dataset Integration**: Six medical datasets covering diverse tasks
- **Dual API Support**: Both InvokeModel and Converse APIs
- **Modular Architecture**: Easy to extend with new models or datasets
- **Comprehensive Metrics**: Task-specific evaluation metrics
- **Rich Documentation**: Setup guides, usage examples, and API references
- **Demo Notebook**: Interactive Jupyter notebook for demonstrations

## Architecture

### High-Level Design

```
┌────────────────────────────────────────────────────────────────────┐
│                    Evaluation Framework                             │
├────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐             │
│  │ CLI Scripts  │  │   Jupyter    │  │    Config    │             │
│  │              │  │   Notebook   │  │    Files     │             │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘             │
│         │                  │                  │                     │
│         └──────────────────┴──────────────────┘                     │
│                            │                                        │
│                  ┌─────────▼─────────┐                             │
│                  │   Evaluator Core  │                             │
│                  └─────────┬─────────┘                             │
│                            │                                        │
│         ┌──────────────────┼──────────────────┐                   │
│         │                  │                  │                    │
│  ┌──────▼──────┐  ┌────────▼────────┐  ┌─────▼─────┐             │
│  │   Bedrock   │  │     Dataset     │  │  Metrics  │             │
│  │   Client    │  │     Adapters    │  │  Engine   │             │
│  └──────┬──────┘  └────────┬────────┘  └─────┬─────┘             │
│         │                  │                  │                    │
└─────────┼──────────────────┼──────────────────┼────────────────────┘
          │                  │                  │
    ┌─────▼────┐    ┌────────▼────────┐   ┌────▼────┐
    │   AWS    │    │   6 Medical     │   │ Results │
    │ Bedrock  │    │   Datasets      │   │ Reports │
    │  Nova    │    │                 │   │  & Viz  │
    └──────────┘    └─────────────────┘   └─────────┘
```

### System Components

1. **Entry Points**: CLI scripts and Jupyter notebook for user interaction
2. **Evaluator Core**: Orchestrates evaluation workflow
3. **Bedrock Client**: AWS SDK wrapper for Nova model inference
4. **Dataset Adapters**: Dataset-specific loading and formatting
5. **Metrics Engine**: Calculation and aggregation of evaluation metrics
6. **Configuration**: YAML-based configuration management
7. **Results & Visualization**: JSON/CSV outputs with plots and charts

## Dataset Analysis

### 1. MedCalc-Bench

**Description**: Medical calculation benchmark with patient notes and clinical calculations

**Task Type**: Medical calculation with step-by-step reasoning

**Data Format**:
- Patient notes (text)
- Questions asking for specific medical values
- Ground truth answers with acceptable ranges
- Step-by-step explanations

**Evaluation Metrics**:
- Answer accuracy (within tolerance range)
- Category-specific accuracy (lab, dosage, risk, etc.)
- Overall accuracy across 1,100 test instances

**Dataset Location**: `/projects/sandbox/MedCalc-Bench/datasets/`

**Integration Points**:
- Existing evaluation infrastructure in `evaluation/` directory
- Can leverage `evaluate.py` for correctness checking
- Supports multiple prompt styles (zero-shot, one-shot, direct)

**Nova Model Suitability**: All models (Micro, Lite, Pro, Premier)

---

### 2. HEAD-QA

**Description**: Healthcare dataset from Spanish medical licensing exams

**Task Type**: Multiple-choice question answering

**Data Format**:
- Questions with 4-5 answer choices
- Topics: Medicine, Nursing, Psychology, Chemistry, Pharmacology, Biology
- Both Spanish and English versions available

**Evaluation Metrics**:
- Accuracy (correct answer selection)
- Per-topic accuracy breakdown
- Supervised vs. unsupervised settings

**Dataset Location**: `/projects/sandbox/head-qa/`

**Integration Points**:
- JSON format data files (train, dev, test splits)
- Existing evaluation scripts (`eval.py`, `models.py`)
- Gold files mapping question IDs to correct answers

**Nova Model Suitability**: All models (Micro, Lite, Pro, Premier)

---

### 3. PubMedQA

**Description**: Biomedical research question answering from PubMed abstracts

**Task Type**: Yes/No/Maybe classification with reasoning

**Data Format**:
- Question based on PubMed abstract
- Context from abstract sections
- Answer: yes, no, or maybe
- Long-form explanation

**Evaluation Metrics**:
- Accuracy on classification
- Reasoning quality (optional)
- Performance on three variants (PQA-L, PQA-U, PQA-A)

**Dataset Location**: `/projects/sandbox/pubmedqa/data/`

**Integration Points**:
- JSON format with PMID keys
- `evaluation.py` script for scoring
- Human performance baselines available

**Nova Model Suitability**: All models (Micro, Lite, Pro, Premier)

---

### 4. MEDEC

**Description**: Medical error detection and correction in clinical notes

**Task Type**: Multi-stage evaluation (detection, extraction, correction)

**Data Format**:
- Clinical notes (correct or with one error)
- Error types: Diagnosis, Management, Treatment, Pharmacotherapy, Causal Organism
- MS and UW collections

**Evaluation Metrics**:
- Error flag prediction (binary classification)
- Sentence extraction accuracy
- Correction generation quality (BLEU, exact match, clinical accuracy)

**Dataset Location**: `/projects/sandbox/MEDEC/MEDEC-MS/`

**Integration Points**:
- JSON/TSV format data
- Three-part evaluation pipeline
- Separate train, validation, and test sets

**Nova Model Suitability**: All models (Micro, Lite, Pro, Premier)

---

### 5. MedHallu

**Description**: Medical hallucination detection benchmark

**Task Type**: Hallucination detection and classification

**Data Format**:
- 10,000 QA pairs from PubMedQA
- Systematically generated hallucinated answers
- Difficulty levels: easy, medium, hard
- Four hallucination categories

**Evaluation Metrics**:
- Detection accuracy
- F1 score per difficulty level
- Category-specific performance
- Precision with "not sure" option

**Dataset Location**: `/projects/sandbox/MedHallu/`

**Integration Points**:
- Dataset generation pipeline
- Detection evaluation scripts
- Bidirectional entailment checking

**Nova Model Suitability**: All models (Micro, Lite, Pro, Premier)

---

### 6. PA-LLaVA

**Description**: Pathology image-text dataset for vision-language tasks

**Task Type**: Visual question answering (VQA) and image classification

**Data Format**:
- Pathology images (human tissue)
- Questions about images
- Classification categories
- Image-caption pairs

**Evaluation Metrics**:
- VQA accuracy
- Classification F1 score
- Caption generation quality (BLEU, ROUGE)
- GPT-4 scoring for generation quality

**Dataset Location**: `/projects/sandbox/PA-LLaVA/`

**Integration Points**:
- Requires multimodal input (image + text)
- PathVQA and PMC-VQA test sets
- Zero-shot classification tasks

**Nova Model Suitability**: **Only Nova Lite, Pro, and Premier** (multimodal support required)

**Special Note**: Nova Micro is text-only and cannot handle image inputs

## Amazon Nova Model Family

### Model Overview

Amazon Nova is a family of foundation models available on AWS Bedrock:

| Model | Type | Capabilities | Use Case | Cost |
|-------|------|-------------|----------|------|
| **Nova Micro** | Text-only | Fast text generation | High-throughput text tasks | Lowest |
| **Nova Lite** | Multimodal | Text, images, video | Cost-effective multimodal | Low |
| **Nova Pro** | Multimodal | Text, images, video | Advanced multimodal tasks | Medium |
| **Nova Premier** | Multimodal | Text, images, video | Most capable, complex reasoning | Highest |

### Model Specifications

#### Nova Micro
- **Model ID**: `amazon.nova-micro-v1:0`
- **Input**: Text only
- **Context Length**: Up to 128K tokens
- **Best For**: Fast text generation, simple reasoning, high-volume tasks
- **Limitations**: No image/video support

#### Nova Lite
- **Model ID**: `amazon.nova-lite-v1:0`
- **Input**: Text, images, video
- **Context Length**: Up to 300K tokens
- **Best For**: Cost-effective multimodal tasks
- **Limitations**: Lower capability than Pro/Premier

#### Nova Pro
- **Model ID**: `amazon.nova-pro-v1:0`
- **Input**: Text, images, video
- **Context Length**: Up to 300K tokens
- **Best For**: Complex reasoning, detailed analysis
- **Limitations**: Higher cost than Lite

#### Nova Premier
- **Model ID**: `amazon.nova-premier-v1:0`
- **Input**: Text, images, video
- **Context Length**: Up to 300K tokens
- **Best For**: Most challenging tasks, highest accuracy
- **Limitations**: Highest cost, may be overkill for simple tasks

### API Support

#### InvokeModel API
- Direct model invocation
- Synchronous responses
- Request/response payload control
- Suitable for: batch processing, predictable workloads

```python
response = bedrock_runtime.invoke_model(
    modelId='amazon.nova-micro-v1:0',
    body=json.dumps({
        "inputText": prompt,
        "textGenerationConfig": {
            "temperature": 0.7,
            "maxTokenCount": 1024
        }
    })
)
```

#### Converse API
- Conversational interface
- Message history management
- System prompts and tool use
- Suitable for: interactive applications, multi-turn conversations

```python
response = bedrock_runtime.converse(
    modelId='amazon.nova-micro-v1:0',
    messages=[
        {"role": "user", "content": [{"text": prompt}]}
    ],
    inferenceConfig={
        "temperature": 0.7,
        "maxTokens": 1024
    }
)
```

### Configuration Parameters

Common parameters for Nova models:

- **temperature** (0.0-1.0): Controls randomness (lower = more deterministic)
- **maxTokens**: Maximum tokens to generate
- **topP** (0.0-1.0): Nucleus sampling threshold
- **topK**: Top-K sampling parameter
- **stopSequences**: List of sequences to stop generation


## Architecture

### High-Level Design

```
┌────────────────────────────────────────────────────────────────────┐
│                    Evaluation Framework                             │
├────────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐             │
│  │ CLI Scripts  │  │   Jupyter    │  │    Config    │             │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘             │
│         └──────────────────┴──────────────────┘                     │
│                            │                                        │
│                  ┌─────────▼─────────┐                             │
│                  │   Evaluator Core  │                             │
│                  └─────────┬─────────┘                             │
│         ┌──────────────────┼──────────────────┐                   │
│  ┌──────▼──────┐  ┌────────▼────────┐  ┌─────▼─────┐             │
│  │   Bedrock   │  │     Dataset     │  │  Metrics  │             │
│  │   Client    │  │     Adapters    │  │  Engine   │             │
│  └──────┬──────┘  └────────┬────────┘  └─────┬─────┘             │
└─────────┼──────────────────┼──────────────────┼────────────────────┘
    ┌─────▼────┐    ┌────────▼────────┐   ┌────▼────┐
    │   AWS    │    │   6 Medical     │   │ Results │
    │ Bedrock  │    │   Datasets      │   │ & Viz   │
    └──────────┘    └─────────────────┘   └─────────┘
```

### System Components

1. **Entry Points**: CLI scripts and Jupyter notebook
2. **Evaluator Core**: Orchestrates evaluation workflow
3. **Bedrock Client**: AWS SDK wrapper for Nova models
4. **Dataset Adapters**: Dataset-specific loading and formatting
5. **Metrics Engine**: Evaluation metrics calculation
6. **Configuration**: YAML-based configuration
7. **Results & Visualization**: JSON/CSV outputs with plots


## Dataset Analysis

### 1. MedCalc-Bench

**Description**: Medical calculation benchmark with patient notes

**Task Type**: Medical calculations with step-by-step reasoning

**Data Format**:
- Patient notes (text)
- Questions for specific medical values
- Ground truth answers with ranges
- Step-by-step explanations

**Evaluation Metrics**:
- Answer accuracy (within tolerance)
- Category-specific accuracy
- Overall accuracy (1,100 test instances)

**Location**: `/projects/sandbox/MedCalc-Bench/datasets/`

**Nova Model Suitability**: All models (Micro, Lite, Pro, Premier)

---

### 2. HEAD-QA

**Description**: Healthcare dataset from Spanish medical exams

**Task Type**: Multiple-choice question answering

**Data Format**:
- Questions with 4-5 answer choices
- Topics: Medicine, Nursing, Psychology, Chemistry, Pharmacology, Biology
- Spanish and English versions

**Evaluation Metrics**:
- Answer accuracy
- Per-topic accuracy

**Location**: `/projects/sandbox/head-qa/`

**Nova Model Suitability**: All models (Micro, Lite, Pro, Premier)

---

### 3. PubMedQA

**Description**: Biomedical research QA from PubMed

**Task Type**: Yes/No/Maybe classification with reasoning

**Data Format**:
- Questions from PubMed abstracts
- Context from abstract sections
- Answer: yes, no, or maybe

**Evaluation Metrics**:
- Classification accuracy
- Performance on PQA-L, PQA-U, PQA-A variants

**Location**: `/projects/sandbox/pubmedqa/data/`

**Nova Model Suitability**: All models (Micro, Lite, Pro, Premier)

---

### 4. MEDEC

**Description**: Medical error detection and correction

**Task Type**: Multi-stage (detection, extraction, correction)

**Data Format**:
- Clinical notes (correct or with error)
- Error types: Diagnosis, Management, Treatment, etc.

**Evaluation Metrics**:
- Error flag prediction
- Sentence extraction accuracy
- Correction generation quality

**Location**: `/projects/sandbox/MEDEC/MEDEC-MS/`

**Nova Model Suitability**: All models (Micro, Lite, Pro, Premier)

---

### 5. MedHallu

**Description**: Medical hallucination detection benchmark

**Task Type**: Hallucination detection and classification

**Data Format**:
- 10,000 QA pairs from PubMedQA
- Hallucinated answers
- Difficulty: easy, medium, hard

**Evaluation Metrics**:
- Detection accuracy
- F1 score per difficulty level

**Location**: `/projects/sandbox/MedHallu/`

**Nova Model Suitability**: All models (Micro, Lite, Pro, Premier)

---

### 6. PA-LLaVA

**Description**: Pathology image-text dataset

**Task Type**: Visual question answering (VQA) and classification

**Data Format**:
- Pathology images
- Questions about images
- Classification categories

**Evaluation Metrics**:
- VQA accuracy
- Classification F1 score
- Caption generation quality

**Location**: `/projects/sandbox/PA-LLaVA/`

**Nova Model Suitability**: **Only Lite, Pro, and Premier** (requires multimodal)

**Special Note**: Nova Micro cannot handle image inputs


## Amazon Nova Model Family

### Model Overview

| Model | Type | Capabilities | Use Case | Cost |
|-------|------|-------------|----------|------|
| **Nova Micro** | Text-only | Fast text generation | High-throughput | Lowest |
| **Nova Lite** | Multimodal | Text, images, video | Cost-effective | Low |
| **Nova Pro** | Multimodal | Text, images, video | Advanced tasks | Medium |
| **Nova Premier** | Multimodal | Text, images, video | Complex reasoning | Highest |

### Model Specifications

#### Nova Micro
- **Model ID**: `amazon.nova-micro-v1:0`
- **Input**: Text only
- **Context**: Up to 128K tokens
- **Best For**: Fast text, simple reasoning

#### Nova Lite
- **Model ID**: `amazon.nova-lite-v1:0`
- **Input**: Text, images, video
- **Context**: Up to 300K tokens
- **Best For**: Cost-effective multimodal

#### Nova Pro
- **Model ID**: `amazon.nova-pro-v1:0`
- **Input**: Text, images, video
- **Context**: Up to 300K tokens
- **Best For**: Complex reasoning

#### Nova Premier
- **Model ID**: `amazon.nova-premier-v1:0`
- **Input**: Text, images, video
- **Context**: Up to 300K tokens
- **Best For**: Most challenging tasks

### API Support

#### InvokeModel API
```python
response = bedrock_runtime.invoke_model(
    modelId='amazon.nova-micro-v1:0',
    body=json.dumps({
        "inputText": prompt,
        "textGenerationConfig": {
            "temperature": 0.7,
            "maxTokenCount": 1024
        }
    })
)
```

#### Converse API
```python
response = bedrock_runtime.converse(
    modelId='amazon.nova-micro-v1:0',
    messages=[
        {"role": "user", "content": [{"text": prompt}]}
    ],
    inferenceConfig={
        "temperature": 0.7,
        "maxTokens": 1024
    }
)
```

### Configuration Parameters

- **temperature** (0.0-1.0): Controls randomness
- **maxTokens**: Maximum tokens to generate
- **topP** (0.0-1.0): Nucleus sampling
- **topK**: Top-K sampling
- **stopSequences**: Stop generation sequences


## Implementation Plan

### Phase 1: Core Infrastructure (Week 1-2)

**Deliverables**:
1. Bedrock client wrapper with error handling
2. Abstract base classes for models and datasets
3. Configuration management system
4. Basic evaluation engine

**Tasks**:
- Set up AWS Bedrock client with retry logic
- Implement InvokeModel and Converse API wrappers
- Create abstract interfaces for extensibility
- Develop YAML configuration parser
- Build basic evaluation orchestrator

### Phase 2: Model Integration (Week 2-3)

**Deliverables**:
1. Nova Micro implementation
2. Nova Lite implementation
3. Nova Pro implementation
4. Nova Premier implementation
5. Model configuration templates

**Tasks**:
- Implement model-specific request formatting
- Handle text-only vs multimodal differences
- Add parameter validation
- Create model switching logic
- Test all models with sample inputs

### Phase 3: Dataset Adapters (Week 3-5)

**Deliverables**:
1. MedCalc-Bench adapter
2. HEAD-QA adapter
3. PubMedQA adapter
4. MEDEC adapter
5. MedHallu adapter
6. PA-LLaVA adapter

**Tasks**:
- Implement dataset loading for each
- Create prompt templates per dataset
- Build response parsers
- Handle dataset-specific formats
- Add data validation

### Phase 4: Evaluation Metrics (Week 5-6)

**Deliverables**:
1. Accuracy metrics
2. F1/Precision/Recall metrics
3. Generation metrics (BLEU, ROUGE)
4. Custom medical metrics
5. Aggregation utilities

**Tasks**:
- Implement standard metrics
- Add medical calculation validation
- Create result aggregation logic
- Build comparison utilities
- Add statistical analysis

### Phase 5: CLI and Notebook (Week 6-7)

**Deliverables**:
1. Main evaluation script
2. Batch evaluation script
3. Result aggregation script
4. Jupyter demonstration notebook
5. Visualization utilities

**Tasks**:
- Build CLI with argparse
- Create batch processing workflow
- Implement result visualization
- Develop Jupyter notebook with examples
- Add progress tracking

### Phase 6: Documentation (Week 7-8)

**Deliverables**:
1. README with setup instructions
2. Dataset preparation guides
3. API documentation
4. Usage examples
5. Troubleshooting guide

**Tasks**:
- Write comprehensive README
- Document each dataset setup
- Create usage examples
- Add API reference
- Include troubleshooting tips


## Directory Structure

```
MedCalc-Bench/
├── bedrock_evaluation/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── bedrock_client.py          # AWS Bedrock client wrapper
│   │   ├── model_interface.py         # Abstract model interface
│   │   ├── dataset_interface.py       # Abstract dataset interface
│   │   └── evaluator.py               # Main evaluation engine
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── nova_base.py               # Base Nova model class
│   │   ├── nova_micro.py              # Nova Micro implementation
│   │   ├── nova_lite.py               # Nova Lite implementation
│   │   ├── nova_pro.py                # Nova Pro implementation
│   │   └── nova_premier.py            # Nova Premier implementation
│   │
│   ├── datasets/
│   │   ├── __init__.py
│   │   ├── medcalc_adapter.py         # MedCalc-Bench adapter
│   │   ├── headqa_adapter.py          # HEAD-QA adapter
│   │   ├── pubmedqa_adapter.py        # PubMedQA adapter
│   │   ├── medec_adapter.py           # MEDEC adapter
│   │   ├── medhallu_adapter.py        # MedHallu adapter
│   │   └── pallava_adapter.py         # PA-LLaVA adapter
│   │
│   ├── config/
│   │   ├── model_config.yaml          # Model configurations
│   │   ├── evaluation_config.yaml     # Evaluation parameters
│   │   └── dataset_config.yaml        # Dataset configurations
│   │
│   ├── notebooks/
│   │   └── bedrock_evaluation_demo.ipynb  # Demo notebook
│   │
│   ├── scripts/
│   │   ├── run_evaluation.py          # Main CLI script
│   │   ├── batch_evaluate.py          # Batch evaluation
│   │   └── aggregate_results.py       # Result aggregation
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── metrics.py                 # Evaluation metrics
│   │   ├── visualization.py           # Visualization utilities
│   │   ├── data_utils.py              # Data processing
│   │   └── logging_utils.py           # Logging configuration
│   │
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── test_models.py             # Model tests
│   │   ├── test_datasets.py           # Dataset tests
│   │   └── test_evaluation.py         # Evaluation tests
│   │
│   ├── results/
│   │   ├── raw/                       # Raw evaluation outputs
│   │   ├── aggregated/                # Aggregated results
│   │   └── visualizations/            # Charts and plots
│   │
│   ├── requirements.txt               # Python dependencies
│   ├── setup.py                       # Package setup
│   └── README.md                      # Documentation
│
└── BEDROCK_EVALUATION_PLAN.md         # This document
```


## Core Components

### 1. Bedrock Client (`core/bedrock_client.py`)

**Purpose**: Unified interface to AWS Bedrock for Nova models

**Key Features**:
- Authentication handling (IAM roles, credentials)
- InvokeModel and Converse API support
- Automatic retry with exponential backoff
- Rate limiting and throttling management
- Error handling and logging

**Example Interface**:
```python
class BedrockClient:
    def __init__(self, region_name='us-east-1', profile_name=None):
        """Initialize Bedrock client"""
        
    def invoke_model(self, model_id, prompt, **kwargs):
        """Invoke model using InvokeModel API"""
        
    def converse(self, model_id, messages, **kwargs):
        """Invoke model using Converse API"""
        
    def invoke_with_retry(self, func, *args, **kwargs):
        """Execute with retry logic"""
```

---

### 2. Model Interface (`core/model_interface.py`)

**Purpose**: Abstract base class for all Nova models

**Key Features**:
- Standardized model interface
- Request/response formatting
- Parameter validation
- Multimodal support detection

**Example Interface**:
```python
class NovaModelInterface(ABC):
    @abstractmethod
    def prepare_request(self, prompt, images=None, **kwargs):
        """Prepare model request payload"""
        
    @abstractmethod
    def parse_response(self, response):
        """Parse model response"""
        
    @abstractmethod
    def supports_multimodal(self):
        """Check if model supports images"""
```

---

### 3. Dataset Interface (`core/dataset_interface.py`)

**Purpose**: Abstract base class for dataset adapters

**Key Features**:
- Standardized dataset loading
- Prompt template management
- Response parsing
- Metric calculation

**Example Interface**:
```python
class DatasetInterface(ABC):
    @abstractmethod
    def load_data(self, split='test'):
        """Load dataset split"""
        
    @abstractmethod
    def format_prompt(self, sample):
        """Format sample into model prompt"""
        
    @abstractmethod
    def parse_model_output(self, output, sample):
        """Parse model output for evaluation"""
        
    @abstractmethod
    def evaluate(self, predictions, ground_truth):
        """Calculate dataset-specific metrics"""
```

---

### 4. Evaluator (`core/evaluator.py`)

**Purpose**: Orchestrates the evaluation workflow

**Key Features**:
- Dataset loading and iteration
- Model invocation
- Result collection
- Progress tracking
- Error recovery

**Example Interface**:
```python
class Evaluator:
    def __init__(self, model, dataset, config):
        """Initialize evaluator"""
        
    def run_evaluation(self):
        """Execute full evaluation"""
        
    def save_results(self, output_path):
        """Save evaluation results"""
        
    def generate_report(self):
        """Generate evaluation report"""
```


## Dataset Adapters

### MedCalc-Bench Adapter

**File**: `datasets/medcalc_adapter.py`

**Responsibilities**:
- Load test data from CSV
- Format patient note + question as prompt
- Parse numerical/categorical answers
- Validate within tolerance ranges
- Calculate category-specific accuracy

**Prompt Template**:
```
You are a medical assistant. Given a patient note and a question, 
calculate the required medical value step-by-step.

Patient Note:
{patient_note}

Question:
{question}

Provide your answer in JSON format:
{"step_by_step_thinking": "...", "answer": "..."}
```

**Evaluation**:
- Exact match for integers/dates
- Within 5% tolerance for decimals
- Category breakdown (lab, dosage, risk, etc.)

---

### HEAD-QA Adapter

**File**: `datasets/headqa_adapter.py`

**Responsibilities**:
- Load JSON format data (train/dev/test)
- Format question with multiple choices
- Extract selected answer
- Calculate accuracy per topic

**Prompt Template**:
```
Answer the following medical question by selecting the correct option.

Question: {question}

Options:
A) {option_a}
B) {option_b}
C) {option_c}
D) {option_d}

Select the correct answer (A, B, C, or D):
```

**Evaluation**:
- Exact match with gold answer
- Topic-specific accuracy (Medicine, Nursing, etc.)

---

### PubMedQA Adapter

**File**: `datasets/pubmedqa_adapter.py`

**Responsibilities**:
- Load JSON data with PMID keys
- Format question with abstract context
- Parse yes/no/maybe classification
- Support reasoning extraction

**Prompt Template**:
```
Based on the following PubMed abstract, answer the question.

Question: {question}

Context:
{abstract_context}

Answer with one of: yes, no, maybe
Provide brief reasoning for your answer.

Response format:
{"answer": "yes/no/maybe", "reasoning": "..."}
```

**Evaluation**:
- Classification accuracy
- Support for all three variants (PQA-L, PQA-U, PQA-A)

---

### MEDEC Adapter

**File**: `datasets/medec_adapter.py`

**Responsibilities**:
- Load clinical notes with error labels
- Three-stage evaluation pipeline
- Extract error sentences
- Generate corrections

**Prompt Template (Stage 1 - Detection)**:
```
Analyze the following clinical note for medical errors.

Clinical Note:
{clinical_note}

Does this note contain a medical error? (yes/no)
If yes, which type: Diagnosis, Management, Treatment, 
Pharmacotherapy, or Causal Organism?

Response: {"has_error": true/false, "error_type": "..."}
```

**Prompt Template (Stage 2 - Extraction)**:
```
Extract the sentence containing the medical error.

Response: {"error_sentence": "..."}
```

**Prompt Template (Stage 3 - Correction)**:
```
Provide a corrected version of the error sentence.

Response: {"corrected_sentence": "..."}
```

**Evaluation**:
- Binary classification for error detection
- Sentence-level exact match
- BLEU/clinical accuracy for corrections

---

### MedHallu Adapter

**File**: `datasets/medhallu_adapter.py`

**Responsibilities**:
- Load QA pairs with hallucinated answers
- Format question with answer to validate
- Detect hallucinations
- Classify hallucination type

**Prompt Template**:
```
Given a medical question and an answer, determine if the answer
contains hallucinations or inaccuracies.

Question: {question}
Answer: {answer}

Does this answer contain hallucinations? (yes/no)
If yes, classify: Misinterpretation, Incomplete Information,
Mechanism Misattribution, or Evidence Fabrication

Response: {"has_hallucination": true/false, "category": "..."}
```

**Evaluation**:
- Detection accuracy
- F1 score per difficulty (easy/medium/hard)
- Category-specific performance

---

### PA-LLaVA Adapter

**File**: `datasets/pallava_adapter.py`

**Responsibilities**:
- Load pathology images with questions
- Format multimodal prompts (image + text)
- Handle VQA and classification tasks
- Support caption generation

**Prompt Template (VQA)**:
```
[IMAGE: base64_encoded_pathology_image]

Question about this pathology image: {question}

Answer:
```

**Prompt Template (Classification)**:
```
[IMAGE: base64_encoded_pathology_image]

Classify this pathology image into one of the following categories:
{categories}

Category:
```

**Evaluation**:
- VQA exact match accuracy
- Classification F1 score
- Caption quality (BLEU, ROUGE)

**Special Handling**:
- Image encoding (base64 or URL)
- Verify model supports multimodal
- Skip if using Nova Micro


## AWS Bedrock Integration

### Authentication Setup

#### Option 1: AWS CLI Configuration
```bash
aws configure
# Enter AWS Access Key ID
# Enter AWS Secret Access Key
# Enter Default region (e.g., us-east-1)
```

#### Option 2: Environment Variables
```bash
export AWS_ACCESS_KEY_ID=your_access_key
export AWS_SECRET_ACCESS_KEY=your_secret_key
export AWS_DEFAULT_REGION=us-east-1
```

#### Option 3: IAM Role (Recommended for EC2/ECS)
Attach IAM role with Bedrock permissions to compute instance.

### Required IAM Permissions

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream",
        "bedrock:Converse",
        "bedrock:ConverseStream"
      ],
      "Resource": [
        "arn:aws:bedrock:*::foundation-model/amazon.nova-*"
      ]
    }
  ]
}
```

### Model Access Request

1. Navigate to AWS Bedrock console
2. Go to "Model access" in left navigation
3. Request access to Amazon Nova models
4. Wait for approval (usually immediate for Nova models)

### Error Handling

**Common Errors**:

1. **ModelAccessDeniedException**
   - Cause: Model access not enabled
   - Solution: Request model access in Bedrock console

2. **ThrottlingException**
   - Cause: Rate limit exceeded
   - Solution: Implement exponential backoff

3. **ValidationException**
   - Cause: Invalid parameters
   - Solution: Check parameter ranges and types

4. **ServiceQuotaExceededException**
   - Cause: Account quota exceeded
   - Solution: Request quota increase

### Rate Limiting Strategy

```python
def invoke_with_backoff(client, model_id, prompt, max_retries=5):
    for attempt in range(max_retries):
        try:
            response = client.invoke_model(model_id, prompt)
            return response
        except ThrottlingException:
            if attempt < max_retries - 1:
                wait_time = (2 ** attempt) + random.random()
                time.sleep(wait_time)
            else:
                raise
```


## Configuration Management

### Model Configuration (`config/model_config.yaml`)

```yaml
models:
  nova_micro:
    model_id: "amazon.nova-micro-v1:0"
    type: "text"
    default_params:
      temperature: 0.7
      maxTokens: 2048
      topP: 0.9
    
  nova_lite:
    model_id: "amazon.nova-lite-v1:0"
    type: "multimodal"
    default_params:
      temperature: 0.7
      maxTokens: 2048
      topP: 0.9
    
  nova_pro:
    model_id: "amazon.nova-pro-v1:0"
    type: "multimodal"
    default_params:
      temperature: 0.7
      maxTokens: 4096
      topP: 0.9
    
  nova_premier:
    model_id: "amazon.nova-premier-v1:0"
    type: "multimodal"
    default_params:
      temperature: 0.7
      maxTokens: 4096
      topP: 0.9
```

### Evaluation Configuration (`config/evaluation_config.yaml`)

```yaml
evaluation:
  batch_size: 10
  max_samples: null  # null = all samples
  save_intermediate: true
  verbose: true
  
bedrock:
  region: "us-east-1"
  profile: null  # AWS profile name
  retry_config:
    max_retries: 5
    base_delay: 1
    max_delay: 60
  
output:
  results_dir: "results"
  format: ["json", "csv"]
  include_raw_responses: true
  
visualization:
  generate_plots: true
  plot_types: ["accuracy_bar", "confusion_matrix", "category_breakdown"]
```

### Dataset Configuration (`config/dataset_config.yaml`)

```yaml
datasets:
  medcalc_bench:
    enabled: true
    path: "../datasets/test_data.csv"
    max_samples: null
    
  head_qa:
    enabled: true
    path: "../head-qa/"
    language: "en"  # "en" or "es"
    split: "test"
    
  pubmedqa:
    enabled: true
    path: "../pubmedqa/data/"
    variant: "pqal"  # "pqal", "pqau", or "pqaa"
    
  medec:
    enabled: true
    path: "../MEDEC/MEDEC-MS/"
    collection: "ms"  # "ms" or "uw"
    split: "test"
    
  medhallu:
    enabled: true
    path: "../MedHallu/"
    difficulty: "all"  # "easy", "medium", "hard", or "all"
    
  pallava:
    enabled: true
    path: "../PA-LLaVA/"
    task: "vqa"  # "vqa" or "classification"
    dataset: "pathvqa"  # "pathvqa" or "pmcvqa"
```


## Evaluation Metrics

### General Metrics

#### Accuracy
```python
accuracy = correct_predictions / total_predictions
```

#### F1 Score
```python
precision = true_positives / (true_positives + false_positives)
recall = true_positives / (true_positives + false_negatives)
f1_score = 2 * (precision * recall) / (precision + recall)
```

### Dataset-Specific Metrics

#### MedCalc-Bench
- **Answer Accuracy**: Percentage within tolerance range
- **Category Accuracy**: Per-category (lab, dosage, risk, etc.)
- **Calculator Accuracy**: Per-calculator type

#### HEAD-QA
- **Overall Accuracy**: Correct answer selection
- **Topic Accuracy**: Per medical topic
- **Language Performance**: English vs Spanish

#### PubMedQA
- **Classification Accuracy**: Yes/No/Maybe
- **Macro F1**: Averaged across classes
- **Per-variant Performance**: PQA-L, PQA-U, PQA-A

#### MEDEC
- **Detection F1**: Error flag prediction
- **Extraction Accuracy**: Correct sentence identified
- **Correction BLEU**: Quality of generated corrections
- **Clinical Accuracy**: Expert-validated corrections

#### MedHallu
- **Detection Accuracy**: Hallucination identified
- **Difficulty F1**: Easy/Medium/Hard performance
- **Category Precision**: Per hallucination type
- **False Positive Rate**: Incorrect flagging

#### PA-LLaVA
- **VQA Accuracy**: Exact match on answers
- **Classification F1**: Multi-class performance
- **BLEU Score**: Caption generation quality
- **ROUGE Score**: Caption semantic overlap

### Aggregation Metrics

#### Cross-Dataset Performance
```python
overall_score = weighted_average(
    [medcalc_acc, headqa_acc, pubmedqa_f1, 
     medec_f1, medhallu_f1, pallava_acc],
    weights=[0.2, 0.15, 0.15, 0.2, 0.15, 0.15]
)
```

#### Model Comparison Matrix
```
                MedCalc  HEAD-QA  PubMedQA  MEDEC  MedHallu  PA-LLaVA
Nova Micro      X.XX%    X.XX%    X.XX%     X.XX%  X.XX%     N/A
Nova Lite       X.XX%    X.XX%    X.XX%     X.XX%  X.XX%     X.XX%
Nova Pro        X.XX%    X.XX%    X.XX%     X.XX%  X.XX%     X.XX%
Nova Premier    X.XX%    X.XX%    X.XX%     X.XX%  X.XX%     X.XX%
```


## Usage Examples

### Basic Evaluation - Single Model, Single Dataset

```bash
cd bedrock_evaluation/scripts

# Evaluate Nova Micro on MedCalc-Bench
python run_evaluation.py \
    --model nova_micro \
    --dataset medcalc_bench \
    --output ../results/nova_micro_medcalc.json

# Evaluate Nova Pro on HEAD-QA
python run_evaluation.py \
    --model nova_pro \
    --dataset head_qa \
    --config ../config/evaluation_config.yaml \
    --output ../results/nova_pro_headqa.json
```

### Batch Evaluation - All Models on One Dataset

```bash
# Evaluate all Nova models on PubMedQA
python batch_evaluate.py \
    --models nova_micro nova_lite nova_pro nova_premier \
    --dataset pubmedqa \
    --output ../results/batch_pubmedqa/
```

### Comprehensive Evaluation - One Model on All Datasets

```bash
# Evaluate Nova Pro on all compatible datasets
python batch_evaluate.py \
    --model nova_pro \
    --datasets medcalc_bench head_qa pubmedqa medec medhallu pallava \
    --output ../results/nova_pro_all/
```

### Custom Parameters

```bash
# Evaluate with custom temperature and max tokens
python run_evaluation.py \
    --model nova_premier \
    --dataset medec \
    --temperature 0.3 \
    --max-tokens 3000 \
    --top-p 0.95 \
    --output ../results/nova_premier_medec_custom.json
```

### Limited Sample Evaluation (for testing)

```bash
# Run on first 100 samples for quick testing
python run_evaluation.py \
    --model nova_micro \
    --dataset medcalc_bench \
    --max-samples 100 \
    --output ../results/test_run.json
```

### Result Aggregation

```bash
# Aggregate results from multiple evaluations
python aggregate_results.py \
    --input-dir ../results/batch_pubmedqa/ \
    --output ../results/aggregated_pubmedqa.csv \
    --generate-plots
```

### Using Configuration Files

```bash
# Run with custom configuration
python run_evaluation.py \
    --config ../config/custom_eval.yaml \
    --output ../results/custom_evaluation.json
```

### Python API Usage

```python
from bedrock_evaluation.core import Evaluator, BedrockClient
from bedrock_evaluation.models import NovaProModel
from bedrock_evaluation.datasets import MedCalcBenchAdapter

# Initialize components
client = BedrockClient(region_name='us-east-1')
model = NovaProModel(client)
dataset = MedCalcBenchAdapter(data_path='../datasets/test_data.csv')

# Create evaluator
evaluator = Evaluator(
    model=model,
    dataset=dataset,
    config={'temperature': 0.7, 'max_tokens': 2048}
)

# Run evaluation
results = evaluator.run_evaluation()

# Save results
evaluator.save_results('results/medcalc_nova_pro.json')

# Generate report
report = evaluator.generate_report()
print(report)
```


## Jupyter Notebook Outline

### `notebooks/bedrock_evaluation_demo.ipynb`

#### Section 1: Setup and Installation
- Install required packages
- Configure AWS credentials
- Import libraries
- Verify Bedrock access

#### Section 2: Quick Start Example
- Load a sample from MedCalc-Bench
- Initialize Nova Micro model
- Run single inference
- Display results

#### Section 3: Model Comparison
- Evaluate same sample on all Nova models
- Compare outputs side-by-side
- Visualize response quality
- Analyze latency and cost

#### Section 4: Dataset Deep Dive
- Explore each dataset structure
- Show sample prompts and responses
- Demonstrate prompt engineering
- Compare dataset characteristics

#### Section 5: Evaluation Metrics
- Calculate accuracy on sample set
- Show metric calculations
- Generate confusion matrices
- Display performance charts

#### Section 6: Multimodal Evaluation (PA-LLaVA)
- Load pathology image
- Format multimodal prompt
- Run VQA with Nova Lite/Pro/Premier
- Display image with predictions

#### Section 7: Batch Processing
- Run evaluation on 50 samples
- Track progress with progress bar
- Aggregate results
- Generate summary statistics

#### Section 8: Advanced Topics
- Custom prompt templates
- Error handling strategies
- Cost optimization techniques
- Performance tuning

#### Section 9: Visualization Gallery
- Accuracy comparison bar charts
- Per-category performance plots
- Model comparison heatmaps
- Error analysis visualizations

#### Section 10: Export and Reporting
- Save results to CSV/JSON
- Generate PDF report
- Create shareable visualizations
- Export for further analysis


## Dataset Preparation Guide

### MedCalc-Bench

**Location**: Already available in `/projects/sandbox/MedCalc-Bench/datasets/`

**Setup**:
```bash
cd /projects/sandbox/MedCalc-Bench/datasets/
# Test data is already available as test_data.csv
# Training data is in train_data.csv.zip

# Extract training data if needed
unzip train_data.csv.zip
```

**Format**: CSV with columns:
- Row Number, Calculator ID, Calculator Name, Category
- Patient Note, Question, Ground Truth Answer
- Lower Limit, Upper Limit, Ground Truth Explanation

**No additional download required** ✓

---

### HEAD-QA

**Location**: `/projects/sandbox/head-qa/`

**Required Data**: Download from official sources

**Setup**:
```bash
cd /projects/sandbox/head-qa/

# Download English HEAD-QA dataset
wget https://drive.google.com/uc?id=1phryJg4FjCFkn0mSCqIOP2-FscAeKGV0 -O EN_HEAD.zip
unzip EN_HEAD.zip

# Or download Spanish version
wget https://drive.google.com/uc?id=1dUIqVwvoZAtbX_-z5axCoe97XNcFo1No -O ES_HEAD.zip
unzip ES_HEAD.zip
```

**Format**: JSON files with questions, answers, and gold labels

**Files**:
- `HEAD_EN.json` or `HEAD.json` (full dataset)
- `train_HEAD_EN.json`, `dev_HEAD_EN.json`, `test_HEAD_EN.json`
- `*.gold` files for answer keys

---

### PubMedQA

**Location**: `/projects/sandbox/pubmedqa/data/`

**Setup**:
```bash
cd /projects/sandbox/pubmedqa/data/

# PQA-L is already available (labeled subset)
# Download PQA-A (artificial)
wget https://drive.google.com/uc?id=15v1x6aQDlZymaHGP7cZJZZYFfeJt2NdS -O ori_pqaa.json

# Download PQA-U (unlabeled)
wget https://drive.google.com/uc?id=1RsGLINVce-0GsDkCLDuLZmoLuzfmoCuQ -O ori_pqau.json

# Split datasets
cd ../preprocess/
python split_dataset.py pqaa
python split_dataset.py pqal
```

**Format**: JSON with PMID keys, questions, contexts, answers

**Files**:
- `test_set.json` (PQA-L test set)
- `ori_pqaa.json` (artificial QA pairs)
- `ori_pqau.json` (unlabeled abstracts)

---

### MEDEC

**Location**: `/projects/sandbox/MEDEC/MEDEC-MS/`

**Setup**:
```bash
cd /projects/sandbox/MEDEC/

# MEDEC-MS is publicly available
# Data should already be in MEDEC-MS/ directory

# For MEDEC-UW, request access via email
# Send request to: medec-uw@googlegroups.com
# Complete Data Usage Agreement (DUA)
```

**Format**: JSON/TSV with clinical notes and error labels

**Files**:
- Training set (2,189 MS texts)
- MS Validation set (574 texts)
- MS Test set (597 texts)
- UW Validation and Test sets (requires DUA)

**Note**: UW collection requires separate access agreement

---

### MedHallu

**Location**: `/projects/sandbox/MedHallu/`

**Setup**:
```bash
cd /projects/sandbox/MedHallu/

# Dataset should be available in repository
# If not, may need to generate using dataset generation scripts

# Check for dataset files
ls -la Dataset\ Generation/
ls -la Detection/
```

**Format**: JSON with questions, answers, hallucination labels

**Components**:
- 10,000 QA pairs
- Hallucination labels and categories
- Difficulty classifications

**May require**: Running dataset generation pipeline if raw data not present

---

### PA-LLaVA

**Location**: `/projects/sandbox/PA-LLaVA/`

**Required**: Multiple external datasets

**Setup**:
```bash
cd /projects/sandbox/PA-LLaVA/

# Download PathVQA
# Source: https://drive.google.com/drive/folders/1G2C2_FUCyYQKCkSeCRRiTTsLDvOAjFj5
# Download and extract to ./data/PathVQA/

# Download PMC-VQA from HuggingFace
# https://huggingface.co/datasets/xmcmic/PMC-VQA

# For domain alignment (optional):
# - PubMedVision-Alignment
# - PMC-OA
# - Quilt-1M

# For zero-shot testing:
# - ICIAR 2018 BACH
# - OSCC
# - ColonPath
```

**Format**: 
- Images (pathology slides)
- JSON with questions and answers
- Classification labels

**Note**: Largest data requirement; images can be several GB

**Recommendation**: Start with PathVQA test set for initial evaluation

---

### Data Verification Script

Create a script to verify all datasets are properly set up:

```bash
#!/bin/bash
# verify_datasets.sh

echo "Verifying dataset availability..."

# MedCalc-Bench
test -f /projects/sandbox/MedCalc-Bench/datasets/test_data.csv && \
    echo "✓ MedCalc-Bench: test_data.csv found" || \
    echo "✗ MedCalc-Bench: test_data.csv MISSING"

# HEAD-QA
test -f /projects/sandbox/head-qa/HEAD_EN.json && \
    echo "✓ HEAD-QA: English dataset found" || \
    echo "✗ HEAD-QA: English dataset MISSING (download required)"

# PubMedQA
test -f /projects/sandbox/pubmedqa/data/test_set.json && \
    echo "✓ PubMedQA: test_set.json found" || \
    echo "✗ PubMedQA: test_set.json MISSING"

# MEDEC
test -d /projects/sandbox/MEDEC/MEDEC-MS && \
    echo "✓ MEDEC: MEDEC-MS directory found" || \
    echo "✗ MEDEC: MEDEC-MS MISSING"

# MedHallu
test -d /projects/sandbox/MedHallu/Detection && \
    echo "✓ MedHallu: Detection directory found" || \
    echo "✗ MedHallu: Dataset may need generation"

# PA-LLaVA
test -d /projects/sandbox/PA-LLaVA/test && \
    echo "✓ PA-LLaVA: test directory found" || \
    echo "✗ PA-LLaVA: Images not downloaded (large download)"

echo "Verification complete!"
```


## Development Roadmap

### Phase 1: Foundation (Weeks 1-2)
**Goal**: Establish core infrastructure

**Deliverables**:
- [ ] Bedrock client with InvokeModel API
- [ ] Bedrock client with Converse API
- [ ] Retry logic and error handling
- [ ] Abstract model interface
- [ ] Abstract dataset interface
- [ ] Configuration parser (YAML)
- [ ] Basic logging system

**Success Criteria**:
- Successfully invoke Nova Micro with sample text
- Configuration loads from YAML files
- Error handling prevents crashes

---

### Phase 2: Model Integration (Weeks 2-3)
**Goal**: Implement all Nova model variants

**Deliverables**:
- [ ] NovaBaseModel class
- [ ] NovaMicroModel implementation
- [ ] NovaLiteModel implementation
- [ ] NovaProModel implementation
- [ ] NovaPremierModel implementation
- [ ] Model factory for easy instantiation
- [ ] Unit tests for each model

**Success Criteria**:
- All models can be instantiated
- Text-only inference works on Micro
- Multimodal inference works on Lite/Pro/Premier
- Models return standardized response format

---

### Phase 3: Dataset Adapters (Weeks 3-5)
**Goal**: Create adapters for all six datasets

**Week 3**:
- [ ] MedCalcBenchAdapter
- [ ] HEADQAAdapter
- [ ] Integration tests

**Week 4**:
- [ ] PubMedQAAdapter
- [ ] MEDECAdapter
- [ ] Integration tests

**Week 5**:
- [ ] MedHalluAdapter
- [ ] PALLaVAAdapter
- [ ] Integration tests

**Success Criteria**:
- Each adapter loads respective dataset
- Prompts formatted correctly
- Responses parsed successfully
- Metrics calculated accurately

---

### Phase 4: Evaluation Engine (Week 5-6)
**Goal**: Build orchestration and metrics

**Deliverables**:
- [ ] Evaluator class
- [ ] Batch processing logic
- [ ] Progress tracking
- [ ] Result collection
- [ ] Metric calculation
- [ ] Result aggregation
- [ ] Error recovery

**Success Criteria**:
- Can run full evaluation on any dataset
- Progress bars show status
- Results saved correctly
- Handles errors gracefully

---

### Phase 5: CLI and Notebook (Week 6-7)
**Goal**: Create user-facing interfaces

**Week 6**:
- [ ] run_evaluation.py script
- [ ] batch_evaluate.py script
- [ ] aggregate_results.py script
- [ ] Command-line argument parsing
- [ ] Help documentation

**Week 7**:
- [ ] Jupyter notebook structure
- [ ] Code cells for each section
- [ ] Visualization examples
- [ ] Markdown documentation
- [ ] Sample outputs

**Success Criteria**:
- CLI scripts work end-to-end
- Notebook runs without errors
- Clear examples for all use cases
- Visualizations render correctly

---

### Phase 6: Visualization (Week 7-8)
**Goal**: Add charts and reports

**Deliverables**:
- [ ] Accuracy bar charts
- [ ] Confusion matrices
- [ ] Category breakdown plots
- [ ] Model comparison heatmaps
- [ ] Export to PNG/PDF
- [ ] Interactive plots (optional)

**Success Criteria**:
- All plot types generate correctly
- Plots saved to files
- Legends and labels clear
- Color schemes professional

---

### Phase 7: Documentation (Week 8)
**Goal**: Comprehensive documentation

**Deliverables**:
- [ ] Main README.md
- [ ] Dataset setup guides
- [ ] API documentation
- [ ] Usage examples
- [ ] Troubleshooting guide
- [ ] FAQ section
- [ ] Architecture documentation

**Success Criteria**:
- User can set up from scratch
- All functions documented
- Examples are clear
- Common issues addressed

---

### Phase 8: Testing and Polish (Week 9)
**Goal**: Ensure production quality

**Deliverables**:
- [ ] Unit tests (80%+ coverage)
- [ ] Integration tests
- [ ] End-to-end tests
- [ ] Performance benchmarks
- [ ] Code review
- [ ] Bug fixes
- [ ] Documentation review

**Success Criteria**:
- All tests pass
- No critical bugs
- Documentation complete
- Code follows best practices

---

### Future Enhancements (Post-Launch)

**Priority 1**:
- [ ] Streaming responses support
- [ ] Cost tracking and estimation
- [ ] Parallel evaluation (multi-threading)
- [ ] Resume interrupted evaluations

**Priority 2**:
- [ ] Web UI for results viewing
- [ ] Comparison with other models (GPT-4, Claude)
- [ ] Fine-tuning evaluation support
- [ ] Custom metric plugins

**Priority 3**:
- [ ] Docker containerization
- [ ] CI/CD pipeline
- [ ] Automated benchmark runs
- [ ] Leaderboard generation


## Dependencies and Requirements

### Python Version
- Python 3.9 or higher (recommended: 3.10+)

### Core Dependencies

```txt
# requirements.txt

# AWS SDK
boto3>=1.28.0
botocore>=1.31.0

# Data Processing
pandas>=2.0.0
numpy>=1.24.0

# Configuration
pyyaml>=6.0

# Evaluation Metrics
scikit-learn>=1.3.0

# Text Processing
transformers>=4.30.0  # For tokenization if needed

# Progress Tracking
tqdm>=4.65.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.14.0  # Optional, for interactive plots

# Jupyter
jupyter>=1.0.0
notebook>=6.5.0
ipywidgets>=8.0.0

# Image Processing (for PA-LLaVA)
Pillow>=10.0.0
opencv-python>=4.8.0  # Optional

# Text Metrics
nltk>=3.8.0
rouge-score>=0.1.2

# Testing
pytest>=7.4.0
pytest-cov>=4.1.0

# Type Checking
mypy>=1.4.0

# Code Quality
black>=23.0.0
flake8>=6.0.0
isort>=5.12.0

# Logging
colorlog>=6.7.0
```

### Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### Optional Dependencies

```bash
# For advanced visualization
pip install plotly kaleido

# For GPU acceleration (if available)
pip install torch torchvision

# For additional NLP metrics
pip install bert-score bleurt
```

### AWS CLI Setup

```bash
# Install AWS CLI (if not already installed)
pip install awscli

# Configure AWS credentials
aws configure
```

### Verification Script

```python
# verify_setup.py

import sys

def check_imports():
    """Verify all required packages can be imported"""
    required = [
        'boto3', 'pandas', 'numpy', 'yaml', 'sklearn',
        'tqdm', 'matplotlib', 'seaborn', 'PIL', 'nltk'
    ]
    
    missing = []
    for package in required:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - MISSING")
            missing.append(package)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\n✓ All required packages installed")
    return True

def check_aws_credentials():
    """Verify AWS credentials are configured"""
    try:
        import boto3
        session = boto3.Session()
        credentials = session.get_credentials()
        if credentials:
            print("✓ AWS credentials configured")
            return True
        else:
            print("✗ AWS credentials not configured")
            return False
    except Exception as e:
        print(f"✗ Error checking AWS credentials: {e}")
        return False

def check_bedrock_access():
    """Verify Bedrock access"""
    try:
        import boto3
        client = boto3.client('bedrock', region_name='us-east-1')
        # Try to list foundation models
        response = client.list_foundation_models()
        print("✓ AWS Bedrock access confirmed")
        return True
    except Exception as e:
        print(f"✗ Cannot access Bedrock: {e}")
        return False

if __name__ == "__main__":
    print("Verifying setup...\n")
    
    print("1. Checking Python packages:")
    imports_ok = check_imports()
    
    print("\n2. Checking AWS credentials:")
    creds_ok = check_aws_credentials()
    
    print("\n3. Checking Bedrock access:")
    bedrock_ok = check_bedrock_access()
    
    if imports_ok and creds_ok and bedrock_ok:
        print("\n✓ Setup verification complete - all checks passed!")
        sys.exit(0)
    else:
        print("\n✗ Setup verification failed - please address issues above")
        sys.exit(1)
```


## Cost Estimation

### AWS Bedrock Pricing (as of 2024)

**Note**: Prices are approximate and may vary by region. Always check current AWS Bedrock pricing.

#### Nova Model Pricing (estimated per 1M tokens)

| Model | Input Tokens | Output Tokens |
|-------|-------------|---------------|
| Nova Micro | $0.035 | $0.14 |
| Nova Lite | $0.06 | $0.24 |
| Nova Pro | $0.80 | $3.20 |
| Nova Premier | $2.00 | $8.00 |

### Evaluation Cost Estimation

#### Per-Dataset Token Estimates

| Dataset | Avg Input | Avg Output | Samples | Total Tokens |
|---------|-----------|------------|---------|--------------|
| MedCalc-Bench | 400 | 200 | 1,100 | 660K |
| HEAD-QA | 300 | 50 | ~6,000 | 2.1M |
| PubMedQA | 500 | 100 | 1,000 | 600K |
| MEDEC | 400 | 300 | 925 | 647K |
| MedHallu | 600 | 150 | 10,000 | 7.5M |
| PA-LLaVA | 200 + img | 50 | ~3,000 | 750K |

#### Cost Examples

**Scenario 1**: Evaluate Nova Micro on MedCalc-Bench
- Input: 440K tokens × $0.035/1M = $0.015
- Output: 220K tokens × $0.14/1M = $0.031
- **Total: ~$0.05**

**Scenario 2**: Evaluate Nova Pro on all text datasets
- Total tokens: ~11.4M (input + output)
- **Estimated cost: ~$25-30**

**Scenario 3**: Full evaluation (all models on all datasets)
- Nova Micro (6 datasets): ~$0.50
- Nova Lite (6 datasets): ~$0.85
- Nova Pro (6 datasets): ~$15-20
- Nova Premier (6 datasets): ~$40-50
- **Total: ~$55-75**

### Cost Optimization Strategies

1. **Use Smaller Samples for Testing**
   ```bash
   --max-samples 100  # Reduce to 1/10th cost
   ```

2. **Start with Micro for Development**
   - Develop and test with Nova Micro (lowest cost)
   - Run full evaluation with other models only when ready

3. **Batch Processing**
   - Group similar prompts together
   - Reduce API calls overhead

4. **Progressive Evaluation**
   - Run on one dataset first
   - Verify results before scaling up

5. **Sample Strategically**
   - Use stratified sampling for representative results
   - Can achieve 90% confidence with 10-20% of samples

### Monitoring Costs

```python
# Add to evaluation script
def estimate_cost(tokens_input, tokens_output, model_name):
    """Estimate cost for evaluation"""
    pricing = {
        'nova_micro': (0.035, 0.14),
        'nova_lite': (0.06, 0.24),
        'nova_pro': (0.80, 3.20),
        'nova_premier': (2.00, 8.00),
    }
    
    input_price, output_price = pricing[model_name]
    cost = (tokens_input * input_price + tokens_output * output_price) / 1_000_000
    return cost

# Track during evaluation
total_input_tokens = 0
total_output_tokens = 0

# After each inference
total_input_tokens += response['usage']['inputTokens']
total_output_tokens += response['usage']['outputTokens']

# Print running total
estimated_cost = estimate_cost(total_input_tokens, total_output_tokens, model_name)
print(f"Running cost estimate: ${estimated_cost:.4f}")
```


## Troubleshooting Guide

### Common Issues and Solutions

#### 1. Authentication Errors

**Error**: `NoCredentialsError: Unable to locate credentials`

**Solution**:
```bash
# Option 1: Configure AWS CLI
aws configure

# Option 2: Set environment variables
export AWS_ACCESS_KEY_ID=your_access_key
export AWS_SECRET_ACCESS_KEY=your_secret_key
export AWS_DEFAULT_REGION=us-east-1

# Option 3: Use AWS profile
aws configure --profile bedrock
export AWS_PROFILE=bedrock
```

---

#### 2. Model Access Denied

**Error**: `AccessDeniedException: You don't have access to the model`

**Solution**:
1. Go to AWS Bedrock Console
2. Navigate to "Model access" in left sidebar
3. Click "Manage model access"
4. Enable Amazon Nova models
5. Wait for approval (usually instant)

---

#### 3. Rate Limiting

**Error**: `ThrottlingException: Rate exceeded`

**Solution**:
```python
# Implement exponential backoff (already in framework)
# Or reduce batch size
--batch-size 5  # Instead of default 10

# Add delays between requests
import time
time.sleep(0.5)  # 500ms delay
```

---

#### 4. Region Availability

**Error**: `Model not available in region`

**Solution**:
```bash
# Check model availability in your region
# Nova models typically available in:
# us-east-1, us-west-2, eu-west-1

# Change region in config or CLI
--region us-east-1
```

---

#### 5. Dataset Loading Errors

**Error**: `FileNotFoundError: Dataset not found`

**Solution**:
```bash
# Verify dataset paths
ls -la /projects/sandbox/MedCalc-Bench/datasets/

# Download missing datasets (see Dataset Preparation Guide)
# Update config with correct paths
```

---

#### 6. Out of Memory (OOM)

**Error**: `MemoryError` or system freeze

**Solution**:
```python
# Reduce batch size
--batch-size 1

# Process datasets sequentially instead of in parallel
# Clear memory between batches
import gc
gc.collect()

# Use sampling
--max-samples 500
```

---

#### 7. Multimodal Errors (PA-LLaVA)

**Error**: `Model does not support images`

**Solution**:
```python
# Verify using multimodal model
# Nova Micro does NOT support images
# Use Nova Lite, Pro, or Premier

# Check image encoding
# Ensure images are base64 encoded or valid URLs
```

---

#### 8. JSON Parsing Errors

**Error**: `JSONDecodeError: Expecting value`

**Solution**:
```python
# Model output may not be valid JSON
# Check raw response
print(response['output'])

# Add error handling in parser
try:
    result = json.loads(response)
except JSONDecodeError:
    # Extract answer with regex
    result = extract_answer_regex(response)
```

---

#### 9. Timeout Errors

**Error**: `ReadTimeoutError` or `ConnectTimeoutError`

**Solution**:
```python
# Increase timeout in Bedrock client
client = boto3.client(
    'bedrock-runtime',
    config=Config(read_timeout=300)  # 5 minutes
)

# Reduce max_tokens if generating too much text
--max-tokens 1024  # Instead of 4096
```

---

#### 10. Permission Issues

**Error**: `UnauthorizedOperation: You are not authorized`

**Solution**:
```json
// Add to IAM policy
{
  "Effect": "Allow",
  "Action": [
    "bedrock:InvokeModel",
    "bedrock:Converse",
    "bedrock:ListFoundationModels"
  ],
  "Resource": "*"
}
```

### Getting Help

#### Check Logs
```bash
# Enable verbose logging
python run_evaluation.py --verbose --debug

# Check log files
tail -f logs/evaluation.log
```

#### Debug Mode
```python
# Add debug flag to see all requests/responses
--debug

# This will print:
# - Full prompts sent to model
# - Complete model responses
# - Token counts
# - Timing information
```

#### Community Support
- AWS Bedrock Documentation: https://docs.aws.amazon.com/bedrock/
- GitHub Issues: (to be created)
- Stack Overflow: Tag with `aws-bedrock` and `amazon-nova`

### Performance Tips

#### 1. Optimize Prompts
- Keep prompts concise but complete
- Use structured output formats (JSON)
- Provide clear examples

#### 2. Use Appropriate Models
- Start with Micro for simple tasks
- Use Lite for cost-effective multimodal
- Reserve Premier for most challenging cases

#### 3. Batch Processing
- Group similar requests
- Use parallel processing where safe
- Monitor rate limits

#### 4. Cache Results
- Save intermediate results
- Resume from checkpoints
- Avoid re-running completed evaluations

#### 5. Sample Strategically
- Use representative samples
- Stratify by difficulty/category
- Validate with full dataset later


## Best Practices

### Code Organization
- Keep models, datasets, and evaluation logic separated
- Use abstract interfaces for extensibility
- Follow PEP 8 style guidelines
- Add type hints for better IDE support

### Error Handling
- Always wrap Bedrock calls in try-except blocks
- Implement retry logic with exponential backoff
- Log errors with full context
- Save partial results to avoid data loss

### Configuration Management
- Use YAML files for configuration
- Allow CLI overrides for flexibility
- Validate configurations before running
- Document all configuration options

### Testing
- Write unit tests for core components
- Add integration tests for API calls
- Test with sample data before full runs
- Verify results manually for sanity

### Documentation
- Keep README up to date
- Document all functions and classes
- Provide usage examples
- Include troubleshooting section

### Version Control
- Commit configuration files separately
- Use .gitignore for results and logs
- Tag releases for reproducibility
- Document breaking changes

## Summary

This evaluation framework provides a comprehensive solution for benchmarking Amazon Nova models on medical AI tasks. Key features include:

✓ **Unified Interface**: Single framework for all Nova models
✓ **Six Medical Datasets**: Diverse evaluation scenarios
✓ **Flexible Configuration**: Easy customization via YAML
✓ **Modular Design**: Extensible for new models/datasets
✓ **Rich Metrics**: Task-specific and aggregated performance
✓ **User-Friendly**: CLI scripts and Jupyter notebook
✓ **Production-Ready**: Error handling, logging, testing

### Next Steps

1. **Review and approve** this implementation plan
2. **Set up development environment** with AWS access
3. **Implement Phase 1** (core infrastructure)
4. **Iterate through phases** following the roadmap
5. **Test thoroughly** with sample data
6. **Document findings** and create usage examples
7. **Deploy and share** with research community

### Success Metrics

- All six datasets successfully integrated
- All four Nova models functional
- Evaluation completes end-to-end
- Results reproducible and valid
- Documentation clear and complete
- Users can run evaluations independently

### Contact and Support

For questions or contributions:
- Create GitHub issues for bugs
- Submit pull requests for enhancements
- Reach out to maintainers for guidance

---

**Document Version**: 1.0
**Last Updated**: 2024
**Status**: Planning Phase
**Next Review**: After Phase 1 completion

---

## Appendix: Quick Reference

### Essential Commands

```bash
# Setup
pip install -r requirements.txt
aws configure

# Single evaluation
python run_evaluation.py --model nova_micro --dataset medcalc_bench

# Batch evaluation
python batch_evaluate.py --model nova_pro --datasets all

# Aggregate results
python aggregate_results.py --input-dir results/

# Run notebook
jupyter notebook notebooks/bedrock_evaluation_demo.ipynb
```

### Key Files

- `core/bedrock_client.py` - AWS Bedrock interface
- `core/evaluator.py` - Main evaluation engine
- `models/nova_*.py` - Model implementations
- `datasets/*_adapter.py` - Dataset adapters
- `config/*.yaml` - Configuration files
- `scripts/run_evaluation.py` - CLI entry point

### Important Links

- AWS Bedrock: https://aws.amazon.com/bedrock/
- Amazon Nova: https://aws.amazon.com/ai/generative-ai/nova/
- Boto3 Docs: https://boto3.amazonaws.com/v1/documentation/api/latest/
- MedCalc-Bench: https://huggingface.co/datasets/ncbi/MedCalc-Bench-v1.2

---

**End of Document**

