#!/usr/bin/env python3
"""
Script para probar la conversación real del usuario
"""

import sys
import os
import logging
import uuid

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_user_conversation():
    """Prueba la conversación real del usuario"""
    try:
        logger.info("🚀 Probando conversación real del usuario...")
        
        from src.llm.model_advanced import LanguageModel, ChatMessage
        
        # Inicializar el modelo
        language_model = LanguageModel(backend="local")
        
        # Crear conversation_id
        conversation_id = str(uuid.uuid4())
        logger.info(f"Conversation ID: {conversation_id}")
        
        # Primera pregunta del usuario
        logger.info("\n" + "="*60)
        logger.info("PRIMERA PREGUNTA DEL USUARIO")
        logger.info("="*60)
        
        pregunta1 = "¿Cuál es el significado del bautismo?"
        logger.info(f"Usuario: {pregunta1}")
        
        # Crear mensaje y obtener respuesta
        chat_message1 = ChatMessage(
            message=pregunta1,
            conversation_id=conversation_id
        )
        
        response1 = language_model.rag_service.chat(chat_message1)
        logger.info(f"Respuesta del sistema:")
        logger.info(f"{response1.response}")
        logger.info(f"Fuentes: {response1.sources}")
        
        # Segunda pregunta del usuario
        logger.info("\n" + "="*60)
        logger.info("SEGUNDA PREGUNTA DEL USUARIO")
        logger.info("="*60)
        
        pregunta2 = "podrias ampliar un poco mas?"
        logger.info(f"Usuario: {pregunta2}")
        
        # Crear mensaje y obtener respuesta
        chat_message2 = ChatMessage(
            message=pregunta2,
            conversation_id=conversation_id
        )
        
        response2 = language_model.rag_service.chat(chat_message2)
        logger.info(f"Respuesta del sistema:")
        logger.info(f"{response2.response}")
        logger.info(f"Fuentes: {response2.sources}")
        
        # Verificar si el contexto se mantuvo
        logger.info("\n" + "="*60)
        logger.info("VERIFICACIÓN DEL CONTEXTO")
        logger.info("="*60)
        
        # Verificar si la segunda respuesta menciona bautismo
        respuesta2_lower = response2.response.lower()
        palabras_clave_bautismo = ["bautismo", "bautizado", "bautizar", "sacramento"]
        
        menciones_bautismo = [palabra for palabra in palabras_clave_bautismo if palabra in respuesta2_lower]
        
        if menciones_bautismo:
            logger.info(f"✅ CONTEXTO MANTENIDO: La segunda respuesta menciona: {menciones_bautismo}")
            logger.info("✅ El sistema entendió que 'ampliar un poco más' se refería al bautismo")
            return True
        else:
            logger.warning("⚠️ CONTEXTO NO MANTENIDO: La segunda respuesta no menciona bautismo")
            logger.warning("❌ El sistema no entendió la referencia al contexto anterior")
            return False
        
    except Exception as e:
        logger.error(f"Error en prueba de conversación: {e}")
        return False

def test_context_extraction():
    """Prueba la extracción de contexto específica"""
    try:
        logger.info("\n" + "="*60)
        logger.info("PRUEBA DE EXTRACCIÓN DE CONTEXTO")
        logger.info("="*60)
        
        from src.llm.model_advanced import AdvancedRAGService
        
        rag_service = AdvancedRAGService()
        
        # Contexto de la primera respuesta (simulado)
        contexto = """**Pregunta 1:** ¿Cuál es el significado del bautismo?

**Respuesta 0:** El significado del bautismo es multifacético y se encuentra profundamente arraigado en la tradición cristiana y católica. Según los fragmentos proporcionados, el bautismo puede entenderse de varias maneras:

1. **Comunión con la muerte de Cristo**: El bautismo simboliza la comunión con la muerte de Cristo. El agua del mar, que simboliza la muerte, se utiliza en el bautismo para representar la muerte al pecado y el renacimiento en Cristo.

2. **Liberación del pecado y del diablo**: El bautismo también significa la liberación del pecado y de su instigador, el diablo. En el rito del bautismo, se pronuncian exorcismos sobre el candidato para liberarlo del poder del diablo.

3. **Nacimiento a la vida nueva en Cristo**: El bautismo constituye el nacimiento a la vida nueva en Cristo. Es el comienzo de la vida cristiana y es necesario para la salvación.

4. **Incorporación a la Iglesia**: El bautismo incorpora a la persona a la Iglesia, haciendo de ella un miembro de la comunidad cristiana. El bautizado recibe el carácter sacramental que lo consagra para el culto religioso cristiano.

5. **Sello de la vida eterna**: El bautismo es considerado el sello de la vida eterna. El fiel que guarda el sello del bautismo hasta el fin puede morir marcado con el signo de la fe, en la espera de la visión bienaventurada de Dios."""
        
        # Extraer palabras clave
        keywords = rag_service._extract_context_keywords(contexto)
        logger.info(f"Palabras clave extraídas del contexto: {keywords}")
        
        # Verificar si se extrajeron palabras relevantes sobre bautismo
        palabras_esperadas = ["bautismo", "sacramento", "cristo", "iglesia", "pecado", "salvación"]
        encontradas = [kw for kw in palabras_esperadas if kw in keywords]
        
        logger.info(f"Palabras esperadas encontradas: {encontradas}")
        
        if len(encontradas) >= 3:
            logger.info("✅ Extracción de contexto exitosa")
            return True
        else:
            logger.warning("⚠️ Extracción de contexto insuficiente")
            return False
        
    except Exception as e:
        logger.error(f"Error en extracción de contexto: {e}")
        return False

def main():
    """Función principal de pruebas"""
    logger.info("🎯 INICIANDO PRUEBAS DE CONVERSACIÓN REAL")
    
    tests = [
        ("Extracción de Contexto", test_context_extraction),
        ("Conversación Real del Usuario", test_user_conversation),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        logger.info(f"\n{'='*60}")
        logger.info(f"Ejecutando: {test_name}")
        logger.info(f"{'='*60}")
        
        try:
            if test_func():
                passed += 1
                logger.info(f"✅ {test_name}: PASÓ")
            else:
                logger.error(f"❌ {test_name}: FALLÓ")
        except Exception as e:
            logger.error(f"❌ {test_name}: ERROR - {e}")
    
    logger.info(f"\n{'='*60}")
    logger.info(f"RESULTADOS: {passed}/{total} pruebas pasaron")
    logger.info(f"{'='*60}")
    
    if passed == total:
        logger.info("🎉 ¡Todas las pruebas pasaron! El contexto funciona correctamente.")
        return 0
    else:
        logger.error("⚠️ Algunas pruebas fallaron. Revisa los errores arriba.")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 