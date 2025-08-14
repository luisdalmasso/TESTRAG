#!/usr/bin/env python3
"""
Script de prueba para verificar la búsqueda semántica avanzada
"""

import os
import sys

# Agregar el directorio src al PATH
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
sys.path.insert(0, src_dir)

from llm.model import AdvancedSemanticSearch, LanguageModel

def test_semantic_search():
    print("🧪 Probando búsqueda semántica avanzada...")
    
    # Crear instancia de búsqueda semántica
    semantic_search = AdvancedSemanticSearch()
    print("✅ Búsqueda semántica inicializada")
    
    # Documentos de prueba
    documents = [
        "La Eucaristía es el sacramento en el cual Jesucristo se hace presente bajo las especies de pan y vino.",
        "El Bautismo es el primer sacramento de la iniciación cristiana que libera del pecado original.",
        "Los siete sacramentos son: Bautismo, Confirmación, Eucaristía, Penitencia, Unción de los Enfermos, Orden Sacerdotal y Matrimonio.",
        "La Santísima Trinidad es el misterio de un solo Dios en tres Personas: Padre, Hijo y Espíritu Santo.",
        "María es la Madre de Dios y Madre de la Iglesia, concebida sin pecado original.",
        "El Papa es el sucesor de San Pedro y el Vicario de Cristo en la Tierra.",
        "La Iglesia Católica es Una, Santa, Católica y Apostólica.",
        "La oración es la elevación del alma a Dios e incluye vocal, meditación y contemplación.",
        "La Confesión es el sacramento por el cual recibimos el perdón de nuestros pecados.",
        "La Misa es la celebración del sacrificio de Cristo en la cruz renovado sacramentalmente."
    ]
    
    # Agregar documentos
    semantic_search.add_documents(documents)
    print(f"✅ {len(documents)} documentos agregados para búsqueda")
    
    # Probar búsqueda por palabras clave
    print("\n1. Probando búsqueda por palabras clave:")
    queries = [
        "¿Qué es la Eucaristía?",
        "¿Cuáles son los sacramentos?",
        "¿Quién es María?",
        "¿Qué es la oración?"
    ]
    
    for query in queries:
        results = semantic_search.search_keyword_based(query, top_k=3)
        print(f"\nQuery: {query}")
        for i, result in enumerate(results, 1):
            print(f"  {i}. Score: {result['score']:.3f} - {result['text'][:60]}...")

def test_hybrid_search():
    print("\n2. Probando búsqueda híbrida:")
    
    try:
        # Inicializar modelo
        model = LanguageModel(backend="local")
        print("✅ Modelo local inicializado")
        
        # Agregar documentos al vector store
        sample_docs = [
            "La Eucaristía es el sacramento más importante de la Iglesia Católica.",
            "El Bautismo nos hace hijos de Dios y miembros de la Iglesia.",
            "Los sacramentos son signos visibles de la gracia invisible de Dios.",
            "La Santísima Trinidad es el misterio central de la fe cristiana.",
            "María es la Madre de Dios y modelo de fe para todos los cristianos."
        ]
        
        for i, doc in enumerate(sample_docs):
            model.add_to_vector_store(doc, {'doc_id': i, 'tipo': 'teologia'})
        
        print(f"✅ {len(sample_docs)} documentos agregados al vector store")
        
        # Probar búsqueda híbrida
        queries = [
            "¿Qué es la Eucaristía?",
            "¿Cuál es el significado del bautismo?",
            "¿Qué son los sacramentos?",
            "¿Quién es María en la Iglesia?"
        ]
        
        for query in queries:
            print(f"\nQuery: {query}")
            results = model.search_vector_store(query, top_k=3, use_hybrid=True)
            
            if isinstance(results, list) and len(results) > 0:
                if isinstance(results[0], dict):
                    # Resultados con metadatos
                    for i, result in enumerate(results[:3], 1):
                        score = result.get('score', 0)
                        text = result.get('text', '')[:80]
                        method = result.get('method', 'unknown')
                        print(f"  {i}. Score: {score:.3f} ({method}) - {text}...")
                else:
                    # Resultados simples
                    for i, result in enumerate(results[:3], 1):
                        print(f"  {i}. {result[:80]}...")
            else:
                print("  No se encontraron resultados")
                
    except Exception as e:
        print(f"❌ Error en búsqueda híbrida: {e}")

def test_advanced_features():
    print("\n3. Probando características avanzadas:")
    
    try:
        # Probar preprocesamiento de texto
        semantic_search = AdvancedSemanticSearch()
        
        test_texts = [
            "La Eucaristía es el SACRAMENTO más importante!",
            "¿Qué es el bautismo? Es el primer sacramento.",
            "Los sacramentos son signos visibles de la gracia."
        ]
        
        print("Preprocesamiento de texto:")
        for text in test_texts:
            processed = semantic_search.preprocess_text(text)
            print(f"  Original: {text}")
            print(f"  Procesado: {processed}")
            print()
        
        # Probar diferentes tipos de queries
        documents = [
            "La Eucaristía es el sacramento en el cual Jesucristo se hace presente.",
            "El Bautismo libera del pecado original y nos hace hijos de Dios.",
            "Los sacramentos son siete: Bautismo, Confirmación, Eucaristía, etc."
        ]
        
        semantic_search.add_documents(documents)
        
        # Queries con diferentes niveles de similitud
        queries = [
            "Eucaristía",  # Palabra exacta
            "sacramento",  # Palabra común
            "Jesucristo presente",  # Frase específica
            "bautismo pecado",  # Múltiples palabras
            "iglesia católica",  # Palabras no presentes
        ]
        
        print("Búsqueda con diferentes tipos de queries:")
        for query in queries:
            results = semantic_search.search_keyword_based(query, top_k=2)
            print(f"\nQuery: '{query}'")
            if results:
                for i, result in enumerate(results, 1):
                    print(f"  {i}. Score: {result['score']:.3f} - {result['text']}")
            else:
                print("  No se encontraron resultados")
                
    except Exception as e:
        print(f"❌ Error en características avanzadas: {e}")

if __name__ == "__main__":
    print("🚀 Iniciando pruebas de búsqueda semántica avanzada...")
    
    test_semantic_search()
    test_hybrid_search()
    test_advanced_features()
    
    print("\n🎉 Pruebas de búsqueda semántica completadas!") 