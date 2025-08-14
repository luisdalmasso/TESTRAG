import pytest
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from main import hello_world, add_numbers

def test_hello_world():
    """Test the hello_world function."""
    result = hello_world()
    assert result == "Hello, World!"

def test_add_numbers():
    """Test the add_numbers function."""
    result = add_numbers(2, 3)
    assert result == 5
    
    result = add_numbers(-1, 1)
    assert result == 0
    
    result = add_numbers(0, 0)
    assert result == 0

def test_add_numbers_with_negative():
    """Test add_numbers with negative values."""
    result = add_numbers(-5, -3)
    assert result == -8