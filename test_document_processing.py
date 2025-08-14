#!/usr/bin/env python3
"""
Script de prueba para verificar el procesamiento de diferentes tipos de documentos
"""

import os
import sys

# Agregar el directorio src al PATH
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
sys.path.insert(0, src_dir)

from llm.model import DocumentProcessor, LanguageModel

def test_document_processor():
    print("🧪 Probando procesamiento de documentos...")
    
    # Crear instancia del procesador
    processor = DocumentProcessor()
    print(f"✅ Procesador inicializado. Formatos soportados: {processor.supported_formats}")
    
    # Probar con texto simple
    print("\n1. Probando procesamiento de texto simple:")
    try:
        sample_text = "Este es un documento de prueba sobre teologia catolica.".encode('utf-8')
        result = processor.extract_text(sample_text, "test.txt")
        print(f"✅ Texto procesado: {result[:50]}...")
    except Exception as e:
        print(f"❌ Error procesando texto: {e}")

def test_language_model_with_documents():
    print("\n2. Probando modelo de lenguaje con procesamiento de documentos:")
    
    try:
        # Inicializar modelo local
        model = LanguageModel(backend="local")
        print("✅ Modelo local inicializado")
        
        # Simular contenido de documento
        sample_content = """
        La Eucaristia es el sacramento en el cual Jesucristo se hace presente bajo las especies de pan y vino. 
        Es el memorial de la pasion, muerte y resurreccion de Cristo. 
        La Iglesia ensena que en la Eucaristia, el pan y el vino se convierten realmente en el Cuerpo y la Sangre de Cristo.
        
        El Bautismo es el primer sacramento de la iniciacion cristiana. 
        Por medio del bautismo, somos liberados del pecado original y renacemos como hijos de Dios.
        """.encode('utf-8')
        
        # Procesar documento
        metadata = {
            'nombre': 'test_document.txt',
            'tipo': 'usuario',
            'tema': 'sacramentos'
        }
        
        text = model.process_document(sample_content, "test_document.txt", metadata)
        print(f"✅ Documento procesado. Longitud: {len(text)} caracteres")
        
        # Probar búsqueda
        search_results = model.search_vector_store("¿Qué es la Eucaristía?", top_k=3)
        print(f"✅ Búsqueda realizada. Encontrados {len(search_results)} resultados")
        
        # Probar respuesta
        answer, refs = model.generate_answer("¿Qué es la Eucaristía?", context=text)
        print(f"✅ Respuesta generada: {answer[:100]}...")
        
    except Exception as e:
        print(f"❌ Error en prueba de modelo: {e}")

def test_chunking():
    print("\n3. Probando chunking de documentos grandes:")
    
    try:
        from llm.model import DocumentChunker
        
        # Crear texto largo
        long_text = "Este es un parrafo de prueba. " * 1000  # ~30,000 caracteres
        
        chunker = DocumentChunker(chunk_size=1000, chunk_overlap=200)
        chunks = chunker.chunk_text(long_text, {'nombre': 'test_large.txt'})
        
        print(f"✅ Documento dividido en {len(chunks)} chunks")
        for i, chunk in enumerate(chunks[:3]):  # Mostrar solo los primeros 3
            print(f"   Chunk {i+1}: {len(chunk['text'])} caracteres")
        
    except Exception as e:
        print(f"❌ Error en chunking: {e}")

if __name__ == "__main__":
    print("🚀 Iniciando pruebas de procesamiento de documentos...")
    
    test_document_processor()
    test_language_model_with_documents()
    test_chunking()
    
    print("\n🎉 Pruebas de procesamiento de documentos completadas!") 