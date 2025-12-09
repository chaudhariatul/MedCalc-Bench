# AWS Bedrock Integration for MedCalc-Bench

This directory contains the AWS Bedrock integration for evaluating models on the MedCalc-Bench dataset. The integration supports Amazon Nova, Anthropic Claude, and Mistral AI models hosted on AWS Bedrock.

## 📋 Overview

The AWS Bedrock integration consists of three main components:

1. **`bedrock_inference.py`** - Core inference module for invoking Bedrock models
2. **`run_bedrock_evaluation.py`** - Orchestration script for running evaluations
3. **`bedrock_benchmark_demo.ipynb`** - Interactive Jupyter notebook demonstrating the workflow

## 🎯 Supported Models

### Amazon Nova Models
- **nova-micro** - Compact model for fast inference
- **nova-lite** - Lightweight model balancing performance and cost
- **nova-pro** - High-performance model for complex tasks
- **nova-2-lite** - Next-gen lightweight model with reasoning capabilities
- **nova-2-pro** - Advanced model with extended reasoning depth controls

### Anthropic Claude Models (via Bedrock)
- **claude-3-sonnet** - Claude 3 Sonnet
- **claude-3-5-sonnet** - Claude 3.5 Sonnet (latest)
- **claude-opus** - Claude 3 Opus (most capable)
- **claude-haiku** - Claude 3 Haiku (fastest)

### Mistral AI Models (via Bedrock)
- **mistral-7b** - Mistral 7B Instruct
- **mistral-large** - Mistral Large
- **mixtral-8x7b** - Mixtral 8x7B Instruct

## 🚀 Quick Start

### Prerequisites

1. **AWS Account with Bedrock Access**
   - Active AWS account
   - Access to AWS Bedrock service
   - Model access granted in Bedrock console

2. **Python Dependencies**
   ```bash
   pip install boto3 pandas tqdm
   ```

3. **AWS Credentials**
   Configure one of the following:
   - AWS CLI: `aws configure`
   - Environment variables: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`
   - IAM role (if running on AWS services)

### Running Evaluations

#### Command-Line Usage

```bash
# List all available models
python run_bedrock_evaluation.py --list-models

# Run evaluation on Nova Pro with zero-shot prompting
python run_bedrock_evaluation.py --model nova-pro --prompt zero_shot

# Run evaluation on Claude 3.5 Sonnet with direct answer
python run_bedrock_evaluation.py --model claude-3-5-sonnet --prompt direct_answer

# Run Nova 2 Pro with medium reasoning depth
python run_bedrock_evaluation.py --model nova-2-pro --prompt zero_shot --reasoning-depth medium

# Specify custom region and data path
python run_bedrock_evaluation.py \
  --model mistral-large \
  --prompt one_shot \
  --region us-west-2 \
  --data-path ../datasets/test_data.csv
```

#### Python API Usage

```python
from bedrock_inference import BedrockInference

# Initialize model
model = BedrockInference("nova-pro", region_name="us-east-1")

# Prepare messages
messages = [
    {
        "role": "system",
        "content": "You are a helpful medical calculator assistant."
    },
    {
        "role": "user",
        "content": "Calculate the BMI for a patient who is 170 cm tall and weighs 70 kg."
    }
]

# Get response
response = model.answer(messages)
print(response)

# For Nova 2 models, use extended reasoning
model_nova2 = BedrockInference("nova-2-pro", region_name="us-east-1")
response = model_nova2.answer(messages, reasoning_depth="medium")
```

## 📊 Understanding Results

### Output Files

Evaluations create the following files in the `outputs/` directory:

1. **`bedrock_<model>_<prompt>.jsonl`**
   - Detailed results for each test instance
   - Contains model answers, explanations, and correctness

2. **`results_bedrock_<model>_<prompt>.json`**
   - Summary statistics including:
     - Overall accuracy
     - Accuracy by calculator category
     - Standard deviations

### Result Format

Each line in the JSONL output contains:

```json
{
  "Row Number": 1,
  "Calculator Name": "BMI Calculator",
  "Calculator ID": "1",
  "Category": "physical",
  "Note ID": "note-001",
  "Patient Note": "Patient is 170 cm tall...",
  "Question": "What is the patient's BMI?",
  "LLM Answer": "24.2",
  "LLM Explanation": "BMI = weight(kg) / height(m)^2...",
  "Ground Truth Answer": "24.22",
  "Ground Truth Explanation": "...",
  "Result": "Correct"
}
```

## 🎓 Interactive Demo

The Jupyter notebook `bedrock_benchmark_demo.ipynb` provides an interactive walkthrough:

1. **Dataset Download** - Load MedCalc-Bench from HuggingFace
2. **AWS Configuration** - Set up credentials and verify access
3. **Model Testing** - Test individual models
4. **Batch Evaluation** - Run evaluations across multiple models
5. **Visualization** - Compare performance with charts

Start the notebook:
```bash
jupyter notebook bedrock_benchmark_demo.ipynb
```

## 🔧 Advanced Features

### Nova 2 Reasoning Depths

Nova 2 models support extended reasoning with three depth levels:

- **short** - Quick reasoning for straightforward problems
- **medium** - Balanced reasoning for moderate complexity
- **long** - Deep reasoning for complex medical calculations

Example:
```bash
python run_bedrock_evaluation.py \
  --model nova-2-pro \
  --prompt zero_shot \
  --reasoning-depth long
```

### Prompt Styles

Three prompting strategies are supported:

1. **direct_answer** - Direct answer without chain-of-thought
   - Fastest inference
   - Suitable for simple calculations

2. **zero_shot** - Zero-shot with chain-of-thought reasoning
   - Shows step-by-step thinking
   - Better for complex problems

3. **one_shot** - One-shot example with chain-of-thought
   - Provides example before query
   - Often best accuracy

### Custom Evaluation Subsets

To evaluate on a subset of the data:

```python
import pandas as pd

# Load full dataset
df = pd.read_csv("../datasets/test_data.csv")

# Create subset (e.g., only lab test calculators)
subset = df[df['Category'] == 'lab test']
subset.to_csv("../datasets/test_data_lab.csv", index=False)

# Run evaluation on subset
python run_bedrock_evaluation.py \
  --model nova-pro \
  --prompt zero_shot \
  --data-path ../datasets/test_data_lab.csv
```

## 🔍 Model-Specific Details

### Request/Response Formats

Each model family uses different formats:

**Amazon Nova:**
```python
# Request format
{
    "messages": [{"role": "user", "content": [{"text": "..."}]}],
    "inferenceConfig": {
        "max_new_tokens": 4096,
        "temperature": 0.0,
        "reasoningDepth": "medium"  # Nova 2 only
    }
}

# Response format
{
    "output": {
        "message": {
            "content": [{"text": "..."}]
        }
    }
}
```

**Anthropic Claude:**
```python
# Request format
{
    "anthropic_version": "bedrock-2023-05-31",
    "system": "System message...",
    "messages": [{"role": "user", "content": "..."}],
    "max_tokens": 4096
}

# Response format
{
    "content": [{"text": "..."}]
}
```

**Mistral AI:**
```python
# Request format
{
    "prompt": "<s>[INST] message [/INST]",
    "max_tokens": 4096,
    "temperature": 0.0
}

# Response format
{
    "outputs": [{"text": "..."}]
}
```

## 🐛 Troubleshooting

### Common Issues

**1. "ModelAccessException" or "ResourceNotFoundException"**
   - **Cause:** Model access not granted in Bedrock console
   - **Solution:** Go to AWS Bedrock console → Model access → Request access

**2. "UnauthorizedOperation" or "AccessDeniedException"**
   - **Cause:** AWS credentials don't have Bedrock permissions
   - **Solution:** Add `bedrock:InvokeModel` permission to IAM role/user

**3. "ThrottlingException" or "TooManyRequestsException"**
   - **Cause:** Exceeded API rate limits
   - **Solution:** Add delays between requests or request quota increase

**4. "ValidationException" with reasoning_depth**
   - **Cause:** Reasoning depth used with non-Nova-2 model
   - **Solution:** Only use `--reasoning-depth` with nova-2-lite or nova-2-pro

### Debug Mode

Enable verbose logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Verify AWS Setup

```python
import boto3

# Check credentials
sts = boto3.client('sts')
identity = sts.get_caller_identity()
print(f"AWS Account: {identity['Account']}")
print(f"ARN: {identity['Arn']}")

# Check Bedrock access
bedrock = boto3.client('bedrock', region_name='us-east-1')
models = bedrock.list_foundation_models()
print(f"Available models: {len(models['modelSummaries'])}")
```

## 📈 Performance Considerations

### Cost Optimization

- Use **nova-lite** or **claude-haiku** for cost-effective evaluations
- Use **direct_answer** prompt style to reduce token usage
- Run on data subsets during development

### Speed Optimization

- Use parallel evaluation (future enhancement)
- Choose faster models: claude-haiku, nova-lite
- Use appropriate reasoning depth (shorter = faster)

### Quality Optimization

- Use **nova-2-pro** or **claude-3-5-sonnet** for best accuracy
- Use **one_shot** or **zero_shot** prompts for better reasoning
- Use **long** reasoning depth for complex calculations

## 📚 Additional Resources

- [AWS Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [MedCalc-Bench Paper](https://arxiv.org/abs/2406.12036)
- [MedCalc-Bench Dataset](https://huggingface.co/datasets/ncbi/MedCalc-Bench-v1.2)
- [Amazon Nova Models](https://aws.amazon.com/bedrock/nova/)
- [Anthropic Claude Documentation](https://docs.anthropic.com/)
- [Mistral AI Documentation](https://docs.mistral.ai/)

## 🤝 Contributing

To add support for new Bedrock models:

1. Add model ID to `MODEL_IDS` dict in `bedrock_inference.py`
2. Determine model family and add format handlers if needed
3. Update documentation and model lists
4. Test with sample evaluation

## 📄 License

This integration follows the MedCalc-Bench license (CC-BY-SA 4.0). AWS Bedrock usage is subject to AWS terms and model-specific licenses.

## 📧 Support

For issues specific to this Bedrock integration, please check:
1. This README's troubleshooting section
2. AWS Bedrock service health
3. Model-specific documentation

For MedCalc-Bench dataset questions, see the main repository README.
