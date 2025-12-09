# AWS Bedrock Integration - Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Configure AWS Credentials

Choose one of these methods:

**Option A: AWS CLI (Recommended)**
```bash
aws configure
# Enter your AWS Access Key ID
# Enter your AWS Secret Access Key
# Enter your default region (e.g., us-east-1)
```

**Option B: Environment Variables**
```bash
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"
export AWS_DEFAULT_REGION="us-east-1"
```

**Option C: IAM Role (for EC2/SageMaker)**
No configuration needed - automatically uses instance role

### Step 2: Request Model Access

1. Go to [AWS Bedrock Console](https://console.aws.amazon.com/bedrock/)
2. Click "Model access" in the left navigation
3. Click "Request model access"
4. Select models you want to use:
   - ✅ Amazon Nova (all versions)
   - ✅ Anthropic Claude (all versions)
   - ✅ Mistral AI (all models)
5. Submit request (usually approved within minutes)

### Step 3: Run Your First Evaluation

```bash
cd /path/to/MedCalc-Bench/evaluation

# List available models
python run_bedrock_evaluation.py --list-models

# Run evaluation (choose any model)
python run_bedrock_evaluation.py --model nova-pro --prompt zero_shot
```

## 📊 Sample Commands

### Basic Evaluations
```bash
# Fast and cost-effective
python run_bedrock_evaluation.py --model nova-lite --prompt direct_answer

# High quality with reasoning
python run_bedrock_evaluation.py --model claude-3-5-sonnet --prompt zero_shot

# Best for medical calculations (Nova 2 with extended reasoning)
python run_bedrock_evaluation.py --model nova-2-pro --prompt zero_shot --reasoning-depth medium
```

### Advanced Options
```bash
# Custom region
python run_bedrock_evaluation.py --model mistral-large --prompt zero_shot --region us-west-2

# Subset of data
python run_bedrock_evaluation.py --model claude-opus --prompt one_shot --data-path custom_data.csv

# One-shot learning
python run_bedrock_evaluation.py --model nova-2-lite --prompt one_shot --reasoning-depth short
```

## 🎯 Choose Your Model

### For Speed & Cost 💨💰
- **nova-lite** - Fast, affordable, good accuracy
- **claude-haiku** - Fastest Claude model
- **nova-micro** - Most economical

### For Best Accuracy 🎯
- **claude-3-5-sonnet** - Best Claude model
- **nova-2-pro** - Best Nova with reasoning
- **mistral-large** - Best Mistral model

### For Medical Calculations 🏥
- **nova-2-pro** with `--reasoning-depth long` - Extended thinking
- **nova-2-lite** with `--reasoning-depth medium` - Balanced
- **claude-3-5-sonnet** - Excellent medical knowledge

## 📈 Check Results

Results are saved in `outputs/` directory:

```bash
# View detailed results
cat outputs/bedrock_nova-pro_zero_shot.jsonl | head -5

# View summary statistics
cat outputs/results_bedrock_nova-pro_zero_shot.json

# Compare accuracies
grep -r "overall" outputs/results_bedrock_*.json
```

## 🎓 Interactive Demo

For a guided walkthrough:

```bash
jupyter notebook bedrock_benchmark_demo.ipynb
```

The notebook includes:
- Dataset download from HuggingFace
- AWS credential verification
- Model testing
- Batch evaluation
- Performance visualization

## 🐛 Troubleshooting

### "ModelAccessException"
**Problem:** Model access not granted  
**Solution:** Request access in Bedrock console (Step 2 above)

### "AccessDeniedException"
**Problem:** IAM permissions missing  
**Solution:** Add `bedrock:InvokeModel` permission to your IAM user/role

### "ThrottlingException"
**Problem:** Rate limit exceeded  
**Solution:** Add delays or request quota increase

### "ModuleNotFoundError: boto3"
**Problem:** boto3 not installed  
**Solution:** `pip install boto3 pandas tqdm`

## 📚 More Information

- **Full Documentation:** See `BEDROCK_README.md`
- **Implementation Details:** See `BEDROCK_IMPLEMENTATION_SUMMARY.md`
- **Test Suite:** Run `python test_bedrock_integration.py`

## 💡 Tips

1. **Start Small:** Test with 10-20 examples first
2. **Use Demo Mode:** Set DEMO_MODE=True in notebook
3. **Monitor Costs:** AWS Bedrock charges per token
4. **Compare Models:** Run same prompt on multiple models
5. **Save Results:** Results are checkpointed - can resume

## 🎉 You're Ready!

Now you can evaluate any Bedrock model on MedCalc-Bench!

```bash
# Example: Complete evaluation flow
python run_bedrock_evaluation.py --model nova-2-pro --prompt zero_shot --reasoning-depth medium
# Wait for completion (may take 1-2 hours for full dataset)
# Check outputs/bedrock_nova-2-pro_zero_shot.jsonl for results
# Check outputs/results_bedrock_nova-2-pro_zero_shot.json for statistics
```

**Questions?** Check the full documentation in `BEDROCK_README.md`
