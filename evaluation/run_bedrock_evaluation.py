"""
AWS Bedrock Model Evaluation Script

Orchestrates the evaluation workflow for AWS Bedrock models on MedCalc-Bench dataset.
Loads test data, invokes Bedrock models, and saves results.
"""

import re
import os
import json
import tqdm
import argparse
import pandas as pd
from bedrock_inference import BedrockInference, list_available_models
from evaluate import check_correctness
from table_stats import compute_overall_accuracy
import sys


def zero_shot(note, question):
    """Zero-shot prompt with chain-of-thought reasoning."""
    system_msg = 'You are a helpful assistant for calculating a score for a given patient note. Please think step-by-step to solve the question and then generate the required score. Your output should only contain a JSON dict formatted as {"step_by_step_thinking": str(your_step_by_step_thinking_procress_to_solve_the_question), "answer": str(short_and_direct_answer_of_the_question)}.'
    user_temp = f'Here is the patient note:\n{note}\n\nHere is the task:\n{question}\n\nPlease directly output the JSON dict formatted as {{"step_by_step_thinking": str(your_step_by_step_thinking_procress_to_solve_the_question), "answer": str(short_and_direct_answer_of_the_question)}}:'
    return system_msg, user_temp


def direct_answer(note, question):
    """Direct answer prompt without chain-of-thought."""
    system_msg = 'You are a helpful assistant for calculating a score for a given patient note. Please output answer only without any other text. Your output should only contain a JSON dict formatted as {"answer": str(value which is the answer to the question)}.'
    user_temp = f'Here is the patient note:\n{note}\n\nHere is the task:\n{question}\n\nPlease directly output the JSON dict formatted as {{"answer": str(value which is the answer to the question)}}:'
    return system_msg, user_temp


def one_shot(note, question, one_shot_question, example_note, example_output):
    """One-shot prompt with example."""
    system_msg = 'You are a helpful assistant for calculating a score for a given patient note. Please think step-by-step to solve the question and then generate the required score. Your output should only contain a JSON dict formatted as {"step_by_step_thinking": str(your_step_by_step_thinking_procress_to_solve_the_question), "answer": str(short_and_direct_answer_of_the_question)}.'
    system_msg += f'Here is an example patient note:\n\n{example_note}'
    system_msg += f'\n\nHere is an example task:\n\n{one_shot_question}'
    system_msg += f'\n\nPlease directly output the JSON dict formatted as {{"step_by_step_thinking": str(your_step_by_step_thinking_procress_to_solve_the_question), "answer": str(value which is the answer to the question)}}:\n\n{json.dumps(example_output)}'
    user_temp = f'Here is the patient note:\n\n{note}\n\nHere is the task:\n\n{question}\n\nPlease directly output the JSON dict formatted as {{"step_by_step_thinking": str(your_step_by_step_thinking_procress_to_solve_the_question), "answer": str(short_and_direct_answer_of_the_question)}}:'
    return system_msg, user_temp


def extract_answer(answer, calid):
    """
    Extract answer and explanation from model response.
    Handles various output formats based on calculator type.
    """
    import math
    import numpy as np
    
    calid = int(calid)
    extracted_answer = re.findall(r'[Aa]nswer":\s*(.*?)\}', answer)
    matches = re.findall(r'"step_by_step_thinking":\s*"([^"]+)"\s*,\s*"[Aa]nswer"', answer)

    if matches:
        last_match = matches[-1]
        explanation = last_match    
    else:
        explanation = "No Explanation"

    if len(extracted_answer) == 0:
        extracted_answer = "Not Found"
    else:
        extracted_answer = extracted_answer[-1].strip().strip('"')
        if extracted_answer == "str(short_and_direct_answer_of_the_question)" or extracted_answer == "str(value which is the answer to the question)" or extracted_answer == "X.XX":
            extracted_answer = "Not Found"
    
    if calid in [13, 68]:
        # Output Type: date
        match = re.search(r"^(0?[1-9]|1[0-2])\/(0?[1-9]|[12][0-9]|3[01])\/(\d{4})", extracted_answer)
        if match:
            month = int(match.group(1))
            day = int(match.group(2))
            year = match.group(3)
            answer = f"{month:02}/{day:02}/{year}"
        else:
            answer = "N/A"

    elif calid in [69]:
        # Output Type: integer (A, B)
        match = re.search(r"\(?[\"\']?(\d+)\s*(weeks?)?[\"\']?,?\s*[\"\']?(\d+)\s*(days?)?[\"\']?\s*\)?", extracted_answer)
        ground_truth = f"({match.group(1)}, {match.group(3)})"
        extracted_answer = extracted_answer.replace("[", "(").replace("]", ")").replace("'", "").replace('"', "")
        match = re.search(r"\(?[\"\']?(\d+)\s*(weeks?)?[\"\']?,?\s*[\"\']?(\d+)\s*(days?)?[\"\']?\s*\)?", extracted_answer)
        if match:
            weeks = match.group(1)
            days = match.group(3)
            answer = f"({weeks}, {days})"
        else:
            answer = "N/A"
    elif calid in [4, 15, 16, 17, 18, 20, 21, 25, 27, 28, 29, 32, 33, 36, 43, 45, 48, 51, 69]:
        # Output Type: integer A
        match = re.search(r"(\d+) out of", extracted_answer)
        if match:
            answer = match.group(1)
        else:
            match = re.search(r"-?\d+(, ?-?\d+)+", extracted_answer)
            if match:
                answer = str(len(match.group(0).split(",")))
            else:
                match = re.findall(r"(-?\d+(\.\d+)?)", extracted_answer)
                if len(match) > 0:
                    answer = match[-1][0]
                else:
                    answer = "N/A"
    elif calid in [2, 3, 5, 6, 7, 8, 9, 10, 11, 19, 22, 23, 24, 26, 30, 31, 38, 39, 40, 44, 46, 49, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67]:
        # Output Type: decimal
        match = re.search(r"str\((.*)\)", extracted_answer)
        if match:
            expression = match.group(1).replace("^", "**").replace("is odd", "% 2 == 1").replace("is even", "% 2 == 0").replace("sqrt", "math.sqrt").replace(".math", "").replace("weight", "").replace("height", "").replace("mg/dl", "").replace("g/dl", "").replace("mmol/L", "").replace("kg", "").replace("cm", "").replace("m²", "").replace("m2", "")
            expression = expression.split('#')[0]
            if expression.count('(') > expression.count(')'):
                expression += ')' * (expression.count('(') - expression.count(')'))
            elif expression.count(')') > expression.count('('):
                expression = '(' * (expression.count(')') - expression.count('(')) + expression
            try:
                answer = eval(expression, {"__builtins__": None}, {"min": min, "pow": pow, "round": round, "abs": abs, "int": int, "float": float, "math": math, "np": np, "numpy": np})
            except:
                print(f"Error in evaluating expression: {expression}")
                answer = "N/A"
        else:
            match = re.search(r"(-?\d+(\.\d+)?)\s*mL/min/1.73", extracted_answer)
            if match:
                answer = eval(match.group(1))
            else:
                match = re.findall(r"(-?\d+(\.\d+)?)\%", extracted_answer)
                if len(match) > 0:
                    answer = eval(match[-1][0]) / 100
                else:
                    match = re.findall(r"(-?\d+(\.\d+)?)", extracted_answer)
                    if len(match) > 0:
                        answer = eval(match[-1][0])
                    else:
                        answer = "N/A"
        if answer != "N/A":
            answer = str(answer)          
 
    return answer, explanation


def run_evaluation(
    model_name: str,
    prompt_style: str,
    region_name: str = "us-east-1",
    reasoning_depth: str = None,
    data_path: str = "../datasets/test_data.csv"
):
    """
    Run evaluation on MedCalc-Bench dataset using AWS Bedrock model.
    
    Args:
        model_name: Name of Bedrock model (e.g., 'nova-pro', 'claude-3-sonnet')
        prompt_style: Prompting strategy ('direct_answer', 'zero_shot', 'one_shot')
        region_name: AWS region for Bedrock
        reasoning_depth: For Nova 2 models ('short', 'medium', 'long')
        data_path: Path to test dataset CSV
    """
    # Create output directory
    if not os.path.exists("outputs"):
        os.makedirs("outputs")
    
    # Setup output file
    output_path = f"bedrock_{model_name}_{prompt_style}.jsonl"
    
    # Check if partial results exist
    if not os.path.exists(os.path.join("outputs", output_path)):
        existing = None
    else:
        existing = pd.read_json(os.path.join("outputs", output_path), lines=True)
        existing["Calculator ID"] = existing["Calculator ID"].astype(str)
        existing["Note ID"] = existing["Note ID"].astype(str)
    
    # Initialize Bedrock model
    print(f"Initializing AWS Bedrock model: {model_name}")
    print(f"Region: {region_name}")
    if reasoning_depth:
        print(f"Reasoning depth: {reasoning_depth}")
    
    try:
        bedrock_model = BedrockInference(model_name, region_name=region_name)
    except Exception as e:
        print(f"Error initializing Bedrock model: {str(e)}")
        print("\nPlease ensure:")
        print("1. AWS credentials are configured")
        print("2. You have access to AWS Bedrock")
        print("3. Model access has been granted in Bedrock console")
        sys.exit(1)
    
    # Load one-shot examples if needed
    if prompt_style == "one_shot":
        with open("one_shot_finalized_explanation.json", "r") as file:
            one_shot_json = json.load(file)
    
    # Load dataset
    print(f"\nLoading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Dataset loaded: {len(df)} instances")
    
    # Process each instance
    print(f"\nRunning evaluation with prompt style: {prompt_style}")
    print("-" * 70)
    
    for index in tqdm.tqdm(range(len(df)), desc="Evaluating"):
        row = df.iloc[index]
        
        patient_note = row["Patient Note"]
        question = row["Question"] 
        calculator_id = str(row["Calculator ID"])
        note_id = str(row["Note ID"])
        
        # Skip if already processed
        if existing is not None:
            if existing[(existing["Calculator ID"] == calculator_id) & (existing["Note ID"] == str(row["Note ID"]))].shape[0] > 0:
                continue
        
        # Generate prompt based on style
        if prompt_style == "zero_shot":
            system, user = zero_shot(patient_note, question)
        elif prompt_style == "one_shot":
            if calculator_id == "24":
                one_shot_question = "Based on the patient's dose of Hydrocortisone IV, what is the equivalent dosage in mg of Dexamethasone PO?"
            else:
                one_shot_question = question
            
            example = one_shot_json[calculator_id]
            system, user = one_shot(
                patient_note, question, one_shot_question,
                example["Patient Note"],
                {
                    "step_by_step_thinking": example["Response"]["step_by_step_thinking"],
                    "answer": example["Response"]["answer"]
                }
            )
        elif prompt_style == "direct_answer":
            system, user = direct_answer(patient_note, question)
        else:
            raise ValueError(f"Unknown prompt style: {prompt_style}")
        
        # Prepare messages
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
        
        # Get answer from model
        try:
            answer = bedrock_model.answer(messages, reasoning_depth=reasoning_depth)
            
            # Extract and evaluate answer
            answer_value, explanation = extract_answer(answer, int(calculator_id))
            
            correctness = check_correctness(
                answer_value, row["Ground Truth Answer"],
                calculator_id, row["Upper Limit"], row["Lower Limit"]
            )
            
            status = "Correct" if correctness else "Incorrect"
            
            outputs = {
                "Row Number": int(row["Row Number"]),
                "Calculator Name": row["Calculator Name"],
                "Calculator ID": calculator_id,
                "Category": row["Category"],
                "Note ID": note_id,
                "Patient Note": patient_note,
                "Question": question,
                "LLM Answer": answer_value, 
                "LLM Explanation": explanation,
                "Ground Truth Answer": row["Ground Truth Answer"],
                "Ground Truth Explanation": row["Ground Truth Explanation"],
                "Result": status
            }
            
            if prompt_style == "direct_answer":
                outputs["LLM Explanation"] = "N/A"
        
        except Exception as e:
            outputs = {
                "Row Number": int(row["Row Number"]),
                "Calculator Name": row["Calculator Name"],
                "Calculator ID": calculator_id,
                "Category": row["Category"],
                "Note ID": note_id,
                "Patient Note": patient_note,
                "Question": question,
                "LLM Answer": str(e), 
                "LLM Explanation": str(e),
                "Ground Truth Answer": row["Ground Truth Answer"],
                "Ground Truth Explanation": row["Ground Truth Explanation"],
                "Result": "Incorrect"
            }
            print(f"Error in {calculator_id} {note_id}: " + str(e))
            
            if prompt_style == "direct_answer":
                outputs["LLM Explanation"] = "N/A"
        
        # Save result
        with open(f"outputs/{output_path}", "a") as f:
            f.write(json.dumps(outputs) + "\n")
    
    # Compute and save statistics
    print("\n" + "-" * 70)
    print("Computing overall accuracy...")
    compute_overall_accuracy(output_path, f"bedrock_{model_name}", prompt_style)
    print("\nEvaluation complete!")
    print(f"Results saved to: outputs/{output_path}")
    print(f"Statistics saved to: outputs/results_bedrock_{model_name}_{prompt_style}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Run MedCalc-Bench evaluation on AWS Bedrock models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available Models:
  Amazon Nova:
    - nova-micro
    - nova-lite
    - nova-pro
    - nova-2-lite (supports reasoning depth)
    - nova-2-pro (supports reasoning depth)
  
  Anthropic Claude:
    - claude-3-sonnet
    - claude-3-5-sonnet
    - claude-opus
    - claude-haiku
  
  Mistral AI:
    - mistral-7b
    - mistral-large
    - mixtral-8x7b

Prompt Styles:
  - direct_answer: Direct answer without reasoning
  - zero_shot: Zero-shot with chain-of-thought
  - one_shot: One-shot example with chain-of-thought

Examples:
  python run_bedrock_evaluation.py --model nova-pro --prompt zero_shot
  python run_bedrock_evaluation.py --model claude-3-5-sonnet --prompt direct_answer
  python run_bedrock_evaluation.py --model nova-2-pro --prompt zero_shot --reasoning-depth medium
        """
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Bedrock model name (e.g., nova-pro, claude-3-sonnet, mistral-large)'
    )
    
    parser.add_argument(
        '--prompt',
        type=str,
        required=True,
        choices=['direct_answer', 'zero_shot', 'one_shot'],
        help='Prompting strategy to use'
    )
    
    parser.add_argument(
        '--region',
        type=str,
        default='us-east-1',
        help='AWS region for Bedrock (default: us-east-1)'
    )
    
    parser.add_argument(
        '--reasoning-depth',
        type=str,
        choices=['short', 'medium', 'long'],
        default=None,
        help='Reasoning depth for Nova 2 models (short, medium, long)'
    )
    
    parser.add_argument(
        '--data-path',
        type=str,
        default='../datasets/test_data.csv',
        help='Path to test dataset CSV'
    )
    
    parser.add_argument(
        '--list-models',
        action='store_true',
        help='List all available models and exit'
    )
    
    args = parser.parse_args()
    
    # List models if requested
    if args.list_models:
        print("Available AWS Bedrock Models:")
        print("=" * 70)
        for family, models in list_available_models().items():
            print(f"\n{family}:")
            for model in models:
                print(f"  - {model}")
        sys.exit(0)
    
    # Validate model name
    all_models = []
    for models in list_available_models().values():
        all_models.extend(models)
    
    if args.model not in all_models:
        print(f"Error: Unknown model '{args.model}'")
        print(f"\nAvailable models: {', '.join(all_models)}")
        print("\nUse --list-models to see all available models organized by family")
        sys.exit(1)
    
    # Warn if reasoning depth is used with non-Nova-2 models
    if args.reasoning_depth and "nova-2" not in args.model:
        print(f"Warning: --reasoning-depth is only applicable to Nova 2 models")
        print(f"Ignoring reasoning-depth parameter for {args.model}\n")
        args.reasoning_depth = None
    
    # Run evaluation
    run_evaluation(
        model_name=args.model,
        prompt_style=args.prompt,
        region_name=args.region,
        reasoning_depth=args.reasoning_depth,
        data_path=args.data_path
    )
