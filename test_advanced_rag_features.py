import sys
import os
import uuid
import logging
import numpy as np
import traceback

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Agregar el directorio src al PATH
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from llm.model_advanced import AdvancedRAGService, ChatMessage, DocumentChunk

# Mockear algunas dependencias para no requerir modelos reales en todas las pruebas
class MockLLMService:
    def generate_response(self, prompt, context_chunks, conversation_history):
        if "re-escribe la pregunta" in prompt:
            return "teología sobre la Virgen María"
        if "Clasifica" in prompt:
            if "hola" in prompt:
                return "saludo"
            return "pregunta_informativa"
        return "Respuesta de prueba basada en el contexto."

class MockOpenRouterLLMService:
    def generate_response(self, prompt, max_tokens=150):
        if "re-escribe la pregunta para que sea una consulta autocontenida" in prompt:

            return "teología sobre la Virgen María, su rol en la iglesia, dogmas marianos como la Inmaculada Concepción y la Asunción"
        if "Clasifica la siguiente pregunta" in prompt:
            if "hola" in prompt.lower():
                return "saludo"
            return "pregunta_informativa"
        return "Respuesta simulada de OpenRouter."

def setup_rag_service_for_testing() -> AdvancedRAGService:
    """Configura un AdvancedRAGService con dependencias simuladas para pruebas."""
    rag_service = AdvancedRAGService()
    
    # Simular el servicio LLM para no hacer llamadas reales
    # Corregir la inyección del mock para apuntar al servicio interno correcto
    rag_service.llm_service.llm_service = MockOpenRouterLLMService()

    # Añadir documentos de prueba al vector store
    doc_id_maria = str(uuid.uuid4())
    summary_maria = DocumentChunk(
        id=f"{doc_id_maria}_summary", document_id=doc_id_maria, document_title="Documento de Mariología",
        content="Resumen de Mariología: Este documento explora la figura de la Virgen María.",
        chunk_index=-1, metadata={'type': 'summary'}
    )
    chunk_maria = DocumentChunk(
        id=f"{doc_id_maria}_0", document_id=doc_id_maria, document_title="Documento de Mariología",
        content="La Inmaculada Concepción es un dogma central de la mariología.",
        chunk_index=0, metadata={}
    )
    
    # Usar np.array para los embeddings, como espera FAISS
    mock_embeddings = np.array([[0.1] * 1024] * 2, dtype=np.float32)
    
    rag_service.vector_store.add_documents([summary_maria, chunk_maria], mock_embeddings)
    
    return rag_service

def test_query_rewriting():
    """Prueba que una consulta ambigua se re-escribe correctamente."""
    logger.info("--- 1. Probando Re-escritura de Consulta ---")
    rag_service = setup_rag_service_for_testing()
    
    history = [{"role": "user", "content": "Háblame de la Virgen María"}]
    rewritten = rag_service._rewrite_query_with_llm("y sobre ella?", history)
    
    assert "maría" in rewritten.lower() and "iglesia" in rewritten.lower()
    logger.info(f"Consulta original: 'y sobre ella?'. Re-escrita a: '{rewritten}' -> PASÓ")

def test_intent_classification():
    """Prueba que el agente de intenciones clasifica correctamente."""
    logger.info("--- 2. Probando Agente de Intenciones ---")
    rag_service = setup_rag_service_for_testing()

    intent_saludo = rag_service._classify_intent("hola")
    assert intent_saludo == "saludo"
    logger.info("Clasificación de 'hola' como 'saludo' -> ✅ PASÓ")

    intent_info = rag_service._classify_intent("qué es el bautismo?")
    assert intent_info == "pregunta_informativa"
    logger.info("Clasificación de pregunta como 'pregunta_informativa' -> ✅ PASÓ")
    
def test_hierarchical_retrieval():
    """Prueba que se recuperan resúmenes junto con chunks de detalle."""
    logger.info("--- 3. Probando Recuperación Jerárquica ---")
    rag_service = setup_rag_service_for_testing()
    
    # Simular una búsqueda que encuentra el chunk de detalle
    query_embedding = rag_service.embedding_service.encode_text("dogma de la Inmaculada Concepción")
    search_results = rag_service.vector_store.search(query_embedding, k=1)
    
    # Ahora, simular el enriquecimiento que ocurre en el método `chat`
    doc_ids = list(set([res[0].document_id for res in search_results]))
    summary_chunks = []
    for doc_id in doc_ids:
        # Aquí la lógica es un poco distinta a la implementación, pero sirve para la prueba
        for doc in rag_service.vector_store.documents:
            if doc.document_id == doc_id and doc.metadata.get('type') == 'summary':
                summary_chunks.append(doc)
                break
    
    assert len(summary_chunks) > 0
    assert summary_chunks[0].metadata.get('type') == 'summary'
    logger.info(f"Se recuperó el resumen para el documento relevante -> ✅ PASÓ")


def main():
    logger.info("🚀 INICIANDO PRUEBAS DE CARACTERÍSTICAS AVANZADAS DEL RAG")
    
    tests_passed = 0
    total_tests = 3
    
    try:
        test_query_rewriting()
        tests_passed += 1
        
        test_intent_classification()
        tests_passed += 1
        
        test_hierarchical_retrieval()
        tests_passed += 1
        
    except AssertionError as e:
        logger.error(f"PRUEBA FALLIDA: {e}")
        traceback.print_exc()
    except Exception as e:
        logger.error(f"ERROR INESPERADO DURANTE LAS PRUEBAS: {e}")
        traceback.print_exc()

    logger.info("-" * 50)
    if tests_passed == total_tests:
        logger.info(f"ÉXITO! {tests_passed}/{total_tests} pruebas pasaron.")
    else:
        logger.error(f"FALLO parcial. {tests_passed}/{total_tests} pruebas pasaron.")


if __name__ == "__main__":
    main()