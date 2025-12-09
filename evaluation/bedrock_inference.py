"""
AWS Bedrock Model Inference Module

This module provides inference capabilities for models hosted on AWS Bedrock including:
- Amazon Nova models (Nova Micro, Nova Lite, Nova Pro, Nova 2 Lite, Nova 2 Pro)
- Anthropic Claude models (Claude 3 Sonnet, Claude 3.5 Sonnet, Claude Opus, Claude Haiku)
- Mistral AI models (Mistral 7B, Mistral Large, Mixtral 8x7B)

Each model family has different request/response formats and parameters.
"""

import json
import os
import re
import boto3
from typing import Dict, List, Any, Optional


class BedrockInference:
    """
    Unified inference class for AWS Bedrock-hosted models.
    Handles model-specific request/response formats and parameters.
    """
    
    # Model ID mappings for AWS Bedrock
    MODEL_IDS = {
        # Amazon Nova models
        "nova-micro": "us.amazon.nova-micro-v1:0",
        "nova-lite": "us.amazon.nova-lite-v1:0",
        "nova-pro": "us.amazon.nova-pro-v1:0",
        "nova-2-lite": "us.amazon.nova-lite-v2:0",
        "nova-2-pro": "us.amazon.nova-pro-v2:0",
        
        # Anthropic Claude models
        "claude-3-sonnet": "anthropic.claude-3-sonnet-20240229-v1:0",
        "claude-3-5-sonnet": "anthropic.claude-3-5-sonnet-20240620-v1:0",
        "claude-opus": "anthropic.claude-3-opus-20240229-v1:0",
        "claude-haiku": "anthropic.claude-3-haiku-20240307-v1:0",
        
        # Mistral AI models
        "mistral-7b": "mistral.mistral-7b-instruct-v0:2",
        "mistral-large": "mistral.mistral-large-2402-v1:0",
        "mixtral-8x7b": "mistral.mixtral-8x7b-instruct-v0:1",
    }
    
    def __init__(self, model_name: str, region_name: str = "us-east-1"):
        """
        Initialize Bedrock inference client.
        
        Args:
            model_name: Short name of the model (e.g., 'nova-pro', 'claude-3-sonnet')
            region_name: AWS region where Bedrock is available
        """
        self.model_name = model_name
        self.region_name = region_name
        
        if model_name not in self.MODEL_IDS:
            raise ValueError(
                f"Unknown model: {model_name}. "
                f"Available models: {list(self.MODEL_IDS.keys())}"
            )
        
        self.model_id = self.MODEL_IDS[model_name]
        
        # Initialize Bedrock runtime client
        self.client = boto3.client(
            service_name='bedrock-runtime',
            region_name=region_name
        )
        
        # Determine model family for format handling
        self.model_family = self._get_model_family()
        
    def _get_model_family(self) -> str:
        """Determine the model family based on model name."""
        if "nova" in self.model_name:
            return "nova"
        elif "claude" in self.model_name:
            return "claude"
        elif "mistral" in self.model_name or "mixtral" in self.model_name:
            return "mistral"
        else:
            raise ValueError(f"Unknown model family for {self.model_name}")
    
    def _format_nova_request(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 0.9,
        reasoning_depth: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Format request for Amazon Nova models.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            reasoning_depth: For Nova 2 models, controls reasoning depth
                           Options: "short", "medium", "long"
        
        Returns:
            Request body formatted for Nova models
        """
        # Nova uses a messages format similar to OpenAI
        formatted_messages = []
        for msg in messages:
            role = msg["role"]
            if role == "system":
                # Nova may handle system messages differently
                # Convert to user message with context
                formatted_messages.append({
                    "role": "user",
                    "content": [{"text": f"System: {msg['content']}"}]
                })
            else:
                formatted_messages.append({
                    "role": role,
                    "content": [{"text": msg["content"]}]
                })
        
        request_body = {
            "messages": formatted_messages,
            "inferenceConfig": {
                "max_new_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            }
        }
        
        # Add reasoning depth for Nova 2 models
        if reasoning_depth and "nova-2" in self.model_name:
            request_body["inferenceConfig"]["reasoningDepth"] = reasoning_depth
        
        return request_body
    
    def _format_claude_request(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 0.9
    ) -> Dict[str, Any]:
        """
        Format request for Anthropic Claude models via Bedrock.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
        
        Returns:
            Request body formatted for Claude models
        """
        # Separate system message from conversation
        system_message = ""
        conversation_messages = []
        
        for msg in messages:
            if msg["role"] == "system":
                system_message = msg["content"]
            else:
                conversation_messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
        
        request_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "messages": conversation_messages
        }
        
        if system_message:
            request_body["system"] = system_message
        
        return request_body
    
    def _format_mistral_request(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 0.9
    ) -> Dict[str, Any]:
        """
        Format request for Mistral AI models via Bedrock.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
        
        Returns:
            Request body formatted for Mistral models
        """
        # Mistral uses a prompt-based format with special tokens
        prompt = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                prompt += f"<s>[INST] {content} "
            elif role == "user":
                if not prompt:
                    prompt = f"<s>[INST] {content} [/INST]"
                else:
                    prompt += f"{content} [/INST]"
            elif role == "assistant":
                prompt += f" {content}</s> "
        
        request_body = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        
        return request_body
    
    def _parse_nova_response(self, response_body: Dict[str, Any]) -> str:
        """Parse response from Nova models."""
        try:
            # Nova returns content in output.message.content array
            content = response_body.get("output", {}).get("message", {}).get("content", [])
            if content and len(content) > 0:
                return content[0].get("text", "")
            return ""
        except Exception as e:
            raise ValueError(f"Error parsing Nova response: {str(e)}")
    
    def _parse_claude_response(self, response_body: Dict[str, Any]) -> str:
        """Parse response from Claude models."""
        try:
            # Claude returns content in content array
            content = response_body.get("content", [])
            if content and len(content) > 0:
                return content[0].get("text", "")
            return ""
        except Exception as e:
            raise ValueError(f"Error parsing Claude response: {str(e)}")
    
    def _parse_mistral_response(self, response_body: Dict[str, Any]) -> str:
        """Parse response from Mistral models."""
        try:
            # Mistral returns outputs array
            outputs = response_body.get("outputs", [])
            if outputs and len(outputs) > 0:
                return outputs[0].get("text", "")
            return ""
        except Exception as e:
            raise ValueError(f"Error parsing Mistral response: {str(e)}")
    
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 0.9,
        reasoning_depth: Optional[str] = None
    ) -> str:
        """
        Generate response from Bedrock model.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 for deterministic)
            top_p: Nucleus sampling parameter
            reasoning_depth: For Nova 2 models, controls extended reasoning
                           Options: "short", "medium", "long"
        
        Returns:
            Generated text response
        """
        # Format request based on model family
        if self.model_family == "nova":
            request_body = self._format_nova_request(
                messages, max_tokens, temperature, top_p, reasoning_depth
            )
        elif self.model_family == "claude":
            request_body = self._format_claude_request(
                messages, max_tokens, temperature, top_p
            )
        elif self.model_family == "mistral":
            request_body = self._format_mistral_request(
                messages, max_tokens, temperature, top_p
            )
        else:
            raise ValueError(f"Unknown model family: {self.model_family}")
        
        # Invoke model
        try:
            response = self.client.invoke_model(
                modelId=self.model_id,
                body=json.dumps(request_body)
            )
            
            # Parse response
            response_body = json.loads(response['body'].read())
            
            # Extract text based on model family
            if self.model_family == "nova":
                text = self._parse_nova_response(response_body)
            elif self.model_family == "claude":
                text = self._parse_claude_response(response_body)
            elif self.model_family == "mistral":
                text = self._parse_mistral_response(response_body)
            else:
                raise ValueError(f"Unknown model family: {self.model_family}")
            
            return text
            
        except Exception as e:
            raise RuntimeError(f"Error invoking Bedrock model {self.model_id}: {str(e)}")
    
    def answer(
        self,
        messages: List[Dict[str, str]],
        reasoning_depth: Optional[str] = None
    ) -> str:
        """
        Generate answer with default parameters suitable for medical calculations.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            reasoning_depth: For Nova 2 models, controls extended reasoning
        
        Returns:
            Generated answer with whitespace normalized
        """
        ans = self.generate(
            messages,
            max_tokens=4096,
            temperature=0.0,  # Deterministic for medical calculations
            top_p=0.9,
            reasoning_depth=reasoning_depth
        )
        
        # Normalize whitespace as done in original implementation
        ans = re.sub(r"\s+", " ", ans)
        
        return ans


# Convenience function to list available models
def list_available_models() -> Dict[str, List[str]]:
    """
    List all available models organized by family.
    
    Returns:
        Dictionary mapping model families to lists of model names
    """
    models_by_family = {
        "Amazon Nova": [
            "nova-micro",
            "nova-lite", 
            "nova-pro",
            "nova-2-lite",
            "nova-2-pro"
        ],
        "Anthropic Claude": [
            "claude-3-sonnet",
            "claude-3-5-sonnet",
            "claude-opus",
            "claude-haiku"
        ],
        "Mistral AI": [
            "mistral-7b",
            "mistral-large",
            "mixtral-8x7b"
        ]
    }
    
    return models_by_family


if __name__ == "__main__":
    # Example usage and testing
    print("Available Bedrock Models:")
    print("-" * 50)
    
    for family, models in list_available_models().items():
        print(f"\n{family}:")
        for model in models:
            print(f"  - {model}")
    
    print("\n" + "-" * 50)
    print("\nTo use this module:")
    print("1. Configure AWS credentials (AWS CLI, environment variables, or IAM role)")
    print("2. Ensure you have access to AWS Bedrock in your region")
    print("3. Request access to specific models in the AWS Bedrock console")
    print("\nExample:")
    print("  from bedrock_inference import BedrockInference")
    print("  model = BedrockInference('nova-pro', region_name='us-east-1')")
    print("  messages = [{'role': 'user', 'content': 'Calculate BMI...'}]")
    print("  response = model.answer(messages)")
