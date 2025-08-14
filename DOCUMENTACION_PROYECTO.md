# Documentación Técnica: Proyecto RAG Teología Católica

## 1. Resumen Ejecutivo
-   **Propósito del Proyecto:** Una aplicación de Generación Aumentada por Recuperación (RAG) con una interfaz web construida en Streamlit, diseñada para responder a preguntas sobre teología católica.
-   **Características Clave:** La aplicación permite el uso de diferentes modelos de LLM (incluyendo OpenAI y una variedad de modelos gratuitos a través de OpenRouter), realiza búsquedas semánticas híbridas combinando vectores y re-ranking, y asegura la persistencia de datos mediante un sistema de doble almacenamiento.
-   **Stack Tecnológico:**
    -   **Lenguaje:** Python 3.x
    -   **Framework Web:** Streamlit
    -   **IA & NLP:** `sentence-transformers`, `faiss-cpu`, `torch`, `transformers`, `openai`
    -   **Base de Datos:** SQLite

## 2. Arquitectura General
El proyecto sigue una arquitectura modular y robusta, separando la interfaz de usuario, la lógica de negocio y la capa de persistencia. Su característica más destacada es un sistema de **doble almacenamiento de datos**:

1.  **Almacenamiento Estructurado (SQLite):** Utilizado para guardar los metadatos de los documentos (nombre, tipo, tema, fecha) y el contenido de texto completo. Esta capa es gestionada por `LeccionarioRetriever` y permite realizar filtrados eficientes basados en atributos.
2.  **Almacenamiento Vectorial (FAISS):** Utilizado para almacenar los embeddings de los chunks de documentos. Gestionado por `AdvancedVectorStore`, este sistema está optimizado para búsquedas de similitud semántica ultrarrápidas, que son el corazón de la funcionalidad RAG.

Este diseño permite a la aplicación combinar lo mejor de ambos mundos: la eficiencia de las consultas estructuradas y la potencia de la búsqueda por significado.

```mermaid
graph TD
    subgraph "Interfaz de Usuario - Streamlit"
        UI[streamlit_app.py]
    end

    subgraph "Backend - Lógica de Negocio"
        LM[Fachada - LanguageModel]
        RAG[Orquestador - AdvancedRAGService]
        LLM[Generador - AdvancedLLMService]
        Embed[Embeddings - AdvancedEmbeddingService]
        Chunker[Chunker - AdvancedDocumentProcessor]
    end
    
    subgraph "Capa de Persistencia de Datos"
        Retriever[Gestor DB - LeccionarioRetriever]
        VectorStore[Gestor Vectores - AdvancedVectorStore]
        DB[(SQLite - rag_docs.db)]
        FAISS[(FAISS - faiss_index.idx & documents.json)]
    end

    UI -- Interacciones del Usuario --> LM
    LM -- Coordina Tareas --> RAG
    
    RAG -- Búsqueda/Generación --> LLM
    RAG -- Creación/Búsqueda de Vectores --> Embed
    RAG -- División de Texto --> Chunker
    RAG -- Acceso a Datos Estructurados --> Retriever
    RAG -- Acceso a Datos Vectoriales --> VectorStore
    
    Retriever -- Lee/Escribe --> DB
    VectorStore -- Lee/Escribe --> FAISS
```

## 3. Descripción Detallada de Componentes

### `src/llm/model_advanced.py`: El Núcleo de la Aplicación
Este archivo contiene la lógica central del sistema RAG.
-   **`AdvancedRAGService`**: Orquesta el flujo de recuperación y generación.
    -   **Proceso de Re-ranking con CrossEncoder:** Para maximizar la relevancia del contexto, el sistema implementa un proceso de dos etapas. Primero, obtiene una lista inicial de documentos candidatos del `VectorStore` (búsqueda rápida). Luego, el `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) toma cada par `[pregunta, documento_candidato]` y calcula un score de relevancia mucho más preciso. Los documentos se re-ordenan según este nuevo score, y solo los mejores son seleccionados para construir el prompt final. Este paso es crucial para filtrar el ruido y mejorar la calidad de la respuesta del LLM.
-   **`AdvancedLLMService`**: Abstrae la comunicación con los modelos de lenguaje. Es notable por su soporte para OpenRouter, lo que permite una gran flexibilidad para cambiar entre diferentes LLMs (ej. Llama, Mixtral).
-   **`AdvancedEmbeddingService`**: Utiliza `sentence-transformers` para convertir texto en embeddings de alta calidad.
-   **`AdvancedVectorStore`**: Gestiona el almacenamiento y la búsqueda en el índice vectorial FAISS.
-   **`AdvancedDocumentProcessor`**: Se encarga del "chunking" inteligente de documentos, dividiendo textos largos en fragmentos semánticamente coherentes.

### `src/ui/streamlit_app.py`: El Panel de Control
Implementa la interfaz de usuario con Streamlit.
-   **Modularidad:** Organizada en pestañas para diferentes funcionalidades (Chat, Carga de Archivos, Historial).
-   **Control del Usuario:** Expone configuraciones avanzadas del backend (búsqueda híbrida, `top_k`) directamente en la UI.
-   **Integración:** Llama a los métodos de `LanguageModel` y `LeccionarioRetriever` para ejecutar las acciones del usuario.
-   **Robustez:** Intenta cargar el `model_advanced.py` y, si falla, recurre al `model.py` como fallback.

### `src/rag/retriever.py`: El Gestor de la Base de Datos
Responsable de la interacción con la base de datos estructurada.
-   **`LeccionarioRetriever`**: Se conecta a una base de datos SQLite (`rag_docs.db`) para gestionar la persistencia a largo plazo de los documentos y sus metadatos.
-   **Funciones CRUD:** Proporciona métodos para crear, leer y eliminar registros de documentos en la base de datos.

## 4. Flujos de Trabajo Clave

### Flujo 1: Realizar una Consulta en el Chat
```mermaid
sequenceDiagram
    participant User
    participant UI (streamlit_app.py)
    participant RAG (AdvancedRAGService)
    participant LLM (AdvancedLLMService)
    participant VectorStore

    User->>UI: Ingresa una pregunta y envía
    UI->>RAG: Llama a chat(message)
    RAG->>VectorStore: Busca chunks relevantes
    VectorStore-->>RAG: Devuelve N resultados
    RAG->>RAG: Re-rankea y filtra los resultados
    RAG->>LLM: Llama a generate_response(prompt con contexto)
    LLM-->>RAG: Devuelve la respuesta generada
    RAG->>UI: Devuelve la ChatResponse
    UI->>User: Muestra la respuesta y las fuentes
```

### Flujo 2: Cargar un Nuevo Documento
```mermaid
sequenceDiagram
    participant User
    participant UI (streamlit_app.py)
    participant Model (LanguageModel)
    participant Retriever (LeccionarioRetriever)
    participant VectorStore

    User->>UI: Sube un archivo y añade metadatos
    UI->>Model: Llama a process_document()
    Model->>Model: Extrae texto, crea chunks, genera embeddings
    Model->>VectorStore: Añade los nuevos vectores
    VectorStore-->>Model: Confirma la adición
    Model-->>UI: Devuelve el texto procesado
    UI->>Retriever: Llama a subir_documento(metadata)
    Retriever-->>UI: Confirma guardado en SQLite
    UI->>User: Muestra mensaje de éxito
```

## 5. Estrategia de Pruebas
El proyecto incluye un conjunto de pruebas unitarias y de integración que validan sus componentes más críticos, asegurando su correcto funcionamiento y facilitando futuros desarrollos.

-   **`test_conversation_context.py`**: Valida la capacidad del sistema para mantener el contexto en un diálogo, una de las características más avanzadas.
-   **`test_document_processing.py`**: Asegura que la cadena de procesamiento de documentos (extracción de texto, chunking, embedding) funciona de extremo a extremo.
-   **`test_semantic_search.py`**: Verifica la correcta implementación de la búsqueda semántica, incluyendo el preprocesamiento de texto y la búsqueda híbrida.
-   **`test_model.py`**: Actúa como una prueba de humo para confirmar que los modelos se pueden inicializar sin errores.

## 6. Guía de Uso y Despliegue
Las instrucciones detalladas para la instalación y el uso se encuentran en el archivo [`README.md`](rag-teologia-catolica/README.md). El despliegue se simplifica mediante el uso de Docker.

1.  **Construir la imagen:**
    `docker build -t rag-teologia-catolica .`
2.  **Ejecutar el contenedor:**
    `docker run --env-file .env -p 8501:8501 rag-teologia-catolica`

## 7. Extensibilidad
La arquitectura modular del proyecto facilita su extensión:
-   **Añadir nuevos LLMs:** Se puede implementar una nueva clase de servicio en `model_advanced.py` (similar a `OpenRouterLLMService`) y añadirla como opción en la UI.
-   **Soportar nuevos tipos de documentos:** Se requeriría modificar el `AdvancedDocumentProcessor` para manejar nuevos formatos de archivo.
-   **Integrar nuevos algoritmos de búsqueda:** La clase `AdvancedRAGService` puede ser extendida para incluir técnicas adicionales como BM25 o diferentes modelos de re-ranking.