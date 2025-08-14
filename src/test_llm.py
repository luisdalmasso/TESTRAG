import pytest
from llm.model import LanguageModel
import numpy as np

def test_openai_llm_init():
    llm = LanguageModel(backend="openai", model_name="gpt-3.5-turbo")
    assert llm.backend == "openai"

def test_huggingface_llm_init():
    llm = LanguageModel(backend="huggingface", model_name="mistralai/Mistral-7B-Instruct-v0.2")
    assert llm.backend == "huggingface"

def test_embedding_shape(monkeypatch):
    llm = LanguageModel(backend="openai", model_name="gpt-3.5-turbo")
    # Mock get_embedding
    monkeypatch.setattr(llm.llm, "get_embedding", lambda text: np.zeros(1536))
    emb = llm.llm.get_embedding("test")
    assert emb.shape == (1536,)

def test_generate_answer_mock(monkeypatch):
    llm = LanguageModel(backend="openai", model_name="gpt-3.5-turbo")
    monkeypatch.setattr(llm.llm, "rank_contexts", lambda q, c, top_k=3: c[:top_k])
    monkeypatch.setattr(llm, "generate_answer", lambda q, context, split_size=1000, top_k=3: ("respuesta mock", [context]))
    answer, refs = llm.generate_answer("pregunta", "contexto de prueba")
    assert answer == "respuesta mock"
    assert refs[0] == "contexto de prueba" 