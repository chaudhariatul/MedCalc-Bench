#!/usr/bin/env python3
"""
Test script for AWS Bedrock integration.
Tests functionality that doesn't require AWS credentials.
"""

import sys
import json
from pathlib import Path

def test_imports():
    """Test that all modules can be imported."""
    print("Test 1: Module Imports")
    print("-" * 70)
    
    try:
        from bedrock_inference import BedrockInference, list_available_models
        print("✓ bedrock_inference module imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Failed to import bedrock_inference: {e}")
        return False


def test_model_list():
    """Test listing available models."""
    print("\nTest 2: List Available Models")
    print("-" * 70)
    
    try:
        from bedrock_inference import list_available_models
        
        models = list_available_models()
        
        # Check structure
        assert isinstance(models, dict), "Should return a dictionary"
        assert len(models) > 0, "Should have at least one model family"
        
        # Check families
        expected_families = ["Amazon Nova", "Anthropic Claude", "Mistral AI"]
        for family in expected_families:
            assert family in models, f"Should include {family}"
            assert len(models[family]) > 0, f"{family} should have models"
        
        # Count total
        total = sum(len(m) for m in models.values())
        print(f"✓ Found {len(models)} model families with {total} total models")
        
        for family, model_list in models.items():
            print(f"  - {family}: {len(model_list)} models")
        
        return True
        
    except Exception as e:
        print(f"✗ Error listing models: {e}")
        return False


def test_model_ids():
    """Test that all model IDs are properly mapped."""
    print("\nTest 3: Model ID Mappings")
    print("-" * 70)
    
    try:
        from bedrock_inference import BedrockInference, list_available_models
        
        models = list_available_models()
        all_models = []
        for model_list in models.values():
            all_models.extend(model_list)
        
        # Check each model has a valid ID
        for model_name in all_models:
            assert model_name in BedrockInference.MODEL_IDS, \
                f"{model_name} missing from MODEL_IDS"
            model_id = BedrockInference.MODEL_IDS[model_name]
            assert isinstance(model_id, str), f"{model_name} ID should be string"
            assert len(model_id) > 0, f"{model_name} ID should not be empty"
        
        print(f"✓ All {len(all_models)} models have valid model IDs")
        
        # Show sample mappings
        print("\nSample mappings:")
        samples = list(BedrockInference.MODEL_IDS.items())[:3]
        for name, model_id in samples:
            print(f"  {name:20} → {model_id}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error checking model IDs: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_families():
    """Test that model family detection works."""
    print("\nTest 4: Model Family Detection")
    print("-" * 70)
    
    try:
        from bedrock_inference import BedrockInference
        
        test_cases = [
            ("nova-pro", "nova"),
            ("nova-2-lite", "nova"),
            ("claude-3-5-sonnet", "claude"),
            ("claude-opus", "claude"),
            ("mistral-7b", "mistral"),
            ("mixtral-8x7b", "mistral"),
        ]
        
        for model_name, expected_family in test_cases:
            # We can't fully initialize without AWS credentials,
            # but we can test the MODEL_IDS mapping
            assert model_name in BedrockInference.MODEL_IDS
            model_id = BedrockInference.MODEL_IDS[model_name]
            
            # Check model ID contains expected family indicator
            if expected_family == "nova":
                assert "nova" in model_id.lower()
            elif expected_family == "claude":
                assert "anthropic" in model_id.lower() or "claude" in model_id.lower()
            elif expected_family == "mistral":
                assert "mistral" in model_id.lower()
        
        print(f"✓ All {len(test_cases)} test cases passed")
        return True
        
    except Exception as e:
        print(f"✗ Error testing model families: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_error_handling():
    """Test error handling for invalid inputs."""
    print("\nTest 5: Error Handling")
    print("-" * 70)
    
    try:
        from bedrock_inference import BedrockInference
        
        # Test 1: Invalid model name
        try:
            model = BedrockInference("invalid-model-name")
            print("✗ Should raise ValueError for invalid model")
            return False
        except ValueError as e:
            print("✓ Correctly raises ValueError for invalid model")
        
        # Test 2: Check error message is helpful
        try:
            model = BedrockInference("nonexistent")
        except ValueError as e:
            error_msg = str(e)
            assert "Available models" in error_msg or "Unknown model" in error_msg
            print("✓ Error messages include helpful information")
        
        return True
        
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_notebook_structure():
    """Test that the Jupyter notebook is properly structured."""
    print("\nTest 6: Notebook Structure")
    print("-" * 70)
    
    try:
        notebook_path = Path(__file__).parent / "bedrock_benchmark_demo.ipynb"
        
        with open(notebook_path, 'r') as f:
            notebook = json.load(f)
        
        # Check basic structure
        assert "cells" in notebook, "Notebook should have cells"
        assert "nbformat" in notebook, "Notebook should have format version"
        assert notebook["nbformat"] == 4, "Should be nbformat version 4"
        
        cells = notebook["cells"]
        assert len(cells) > 0, "Notebook should have at least one cell"
        
        # Count cell types
        markdown_cells = sum(1 for c in cells if c["cell_type"] == "markdown")
        code_cells = sum(1 for c in cells if c["cell_type"] == "code")
        
        print(f"✓ Notebook structure is valid")
        print(f"  - Total cells: {len(cells)}")
        print(f"  - Markdown cells: {markdown_cells}")
        print(f"  - Code cells: {code_cells}")
        print(f"  - Format version: {notebook['nbformat']}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error checking notebook: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_readme_exists():
    """Test that documentation exists."""
    print("\nTest 7: Documentation")
    print("-" * 70)
    
    try:
        readme_path = Path(__file__).parent / "BEDROCK_README.md"
        
        assert readme_path.exists(), "BEDROCK_README.md should exist"
        
        with open(readme_path, 'r') as f:
            content = f.read()
        
        # Check for key sections
        required_sections = [
            "Supported Models",
            "Quick Start",
            "AWS",
            "Nova",
            "Claude",
            "Mistral",
        ]
        
        missing = []
        for section in required_sections:
            if section not in content:
                missing.append(section)
        
        if missing:
            print(f"✗ README missing sections: {missing}")
            return False
        
        print(f"✓ Documentation exists and contains required sections")
        print(f"  - File size: {len(content)} bytes")
        print(f"  - Lines: {len(content.splitlines())}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error checking documentation: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 70)
    print("AWS Bedrock Integration Test Suite")
    print("=" * 70)
    print()
    
    tests = [
        test_imports,
        test_model_list,
        test_model_ids,
        test_model_families,
        test_error_handling,
        test_notebook_structure,
        test_readme_exists,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"\n✗ Test failed with exception: {e}")
            import traceback
            traceback.print_exc()
            results.append(False)
    
    # Summary
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("\n✓ All tests passed!")
        return 0
    else:
        print(f"\n✗ {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
