#!/usr/bin/env python3
"""
Script de prueba para verificar que el modelo funciona correctamente
"""

import os
import sys

# Agregar el directorio src al PATH
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
sys.path.insert(0, src_dir)

from llm.model import LanguageModel

def test_model():
    print("🧪 Probando inicialización del modelo...")
    
    # Probar con OpenAI
    print("\n1. Probando con OpenAI:")
    try:
        model_openai = LanguageModel(model_name="gpt-3.5-turbo")
        print("✅ OpenAI inicializado correctamente")
        
        # Probar respuesta simple
        answer, refs = model_openai.generate_answer("¿Qué es la teología?", context="La teología es el estudio de Dios y las cosas divinas.")
        print(f"✅ Respuesta generada: {answer[:100]}...")
        
    except Exception as e:
        print(f"❌ Error con OpenAI: {e}")
    
    print("\n🎉 Pruebas completadas!")

if __name__ == "__main__":
    test_model() 