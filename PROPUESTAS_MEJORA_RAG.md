# Propuestas de Mejora para el Sistema RAG

## Diagnóstico
El sistema RAG actual es funcional pero sufre de una debilidad crítica en la **etapa de recuperación (Retrieval)**. Se basa principalmente en la similitud semántica de palabras clave, lo que lleva a recuperar contextos irrelevantes cuando la pregunta del usuario es compleja, abstracta o utiliza terminología que no está presente literalmente en los textos.

El objetivo de estas mejoras es pasar de una "búsqueda de palabras" a una "comprensión de intenciones".

---

## Propuestas Estratégicas

### 1. Re-escritura de la Consulta (Query Rewriting)

**Problema:** El usuario puede hacer preguntas ambiguas, con errores tipográficos o que dependen fuertemente del contexto de la conversación (ej. "y qué hay de ella?").

**Solución:** Introducir un paso previo a la búsqueda donde un LLM re-escribe la pregunta del usuario para hacerla más clara y autocontenida.

-   **Sub-técnica A: Expansión de la Consulta:**
    -   **Descripción:** Dada una pregunta como "mariología", el LLM la expandiría a una búsqueda más rica como "`teología sobre la Virgen María, su rol en la iglesia, dogmas marianos como la Inmaculada Concepción y la Asunción`". Esto aumentaría enormemente la superficie de búsqueda.
-   **Sub-técnica B: Resolución de Contexto Conversacional:**
    -   **Descripción:** Para una pregunta como "amplía más", el LLM la transformaría en una pregunta completa basada en el historial, como "`Explica en mayor detalle el significado teológico del bautismo como liberación del pecado y renacimiento en Cristo.`"

**Implementación:**
-   Modificar `AdvancedRAGService` para añadir una llamada al LLM **antes** del `_enhanced_semantic_search`.
-   Añadir al prompt del sistema instrucciones como: "`Re-escribe la siguiente pregunta del usuario para que sea óptima para una búsqueda semántica en una base de datos vectorial. Expande términos y resuelve referencias contextuales.`"

### 2. Recuperación Jerárquica (Hierarchical Retrieval)

**Problema:** El "chunking" de documentos grandes, aunque necesario, crea fragmentos aislados. A veces, para responder una pregunta, se necesita el contexto de la sección o el capítulo completo del que proviene el chunk.

**Solución:** Implementar una estrategia de dos niveles. Primero, recuperar los chunks más relevantes (como ahora). Segundo, recuperar los **resúmenes de las secciones o capítulos** a los que pertenecen esos chunks y usarlos para enriquecer el contexto final.

**Implementación:**
1.  **Procesamiento de Documentos Mejorado:** Modificar `AdvancedDocumentProcessor` para que, además de crear chunks, genere resúmenes de secciones o capítulos de documentos largos (ej. cada N párrafos). Estos resúmenes se almacenarían como `DocumentChunk` con metadatos especiales (ej. `{"type": "summary"}`).
2.  **Flujo RAG Modificado:** En `AdvancedRAGService.chat`, después de la búsqueda inicial de chunks:
    -   Identificar los `document_id` de los chunks recuperados.
    -   Realizar una segunda búsqueda en el `VectorStore` para encontrar los chunks de tipo "summary" asociados a esos `document_id`.
    -   Combinar los chunks de detalle y los resúmenes de sección para construir el contexto final para el LLM.

### 3. Agente de Intenciones (Intent Agent)

**Problema:** No todas las preguntas buscan recuperar información. Algunas pueden ser saludos ("hola"), preguntas sobre las capacidades del sistema ("¿qué puedes hacer?") o peticiones de resumen.

**Solución:** Implementar un agente clasificador simple al inicio del flujo.

**Implementación:**
-   **En `AdvancedRAGService.chat`, antes de nada:**
    -   Hacer una llamada rápida a un LLM con un prompt de clasificación: "`Clasifica la siguiente pregunta del usuario en una de estas categorías: [saludo, pregunta_informativa, petición_de_resumen, pregunta_sobre_capacidades].`"
    -   Usar un `if/elif/else` para dirigir la pregunta:
        -   Si es `saludo`, dar una respuesta predefinida.
        -   Si es `pregunta_informativa`, ejecutar el flujo RAG normal.
        -   Si es `petición_de_resumen`, buscar chunks relevantes y pedirle específicamente al LLM que los resuma.
        -   Si es `pregunta_sobre_capacidades`, responder desde una base de conocimientos interna.

---
## Conclusión de Propuestas

Estas tres estrategias, implementadas de forma incremental, transformarían el sistema de un RAG simple a una arquitectura mucho más sofisticada y consciente del contexto, capaz de manejar una gama más amplia de interacciones de usuario y proporcionar respuestas significativamente más precisas y relevantes.