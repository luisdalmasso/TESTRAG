# Explicación Detallada del Código Fuente

Este documento ofrece un análisis exhaustivo, casi línea por línea, de los archivos de código más importantes que componen el proyecto `rag-teologia-catolica`.

## 1. El Núcleo de IA: `src/llm/model_advanced.py`

Este archivo es el cerebro de la aplicación. Contiene todas las clases y la lógica para el procesamiento del lenguaje natural, la búsqueda semántica y la generación de respuestas.

### 1.1. Modelos de Datos (Pydantic)

El código comienza definiendo estructuras de datos claras usando `Pydantic`. Esto asegura que los datos que fluyen a través del sistema (chunks, mensajes de chat, respuestas) tengan un formato consistente y validado.

```python
# Líneas 22-41
class DocumentChunk(BaseModel): ...
class ChatMessage(BaseModel): ...
class ChatResponse(BaseModel): ...
```

### 1.2. `AdvancedEmbeddingService`: El Traductor a Vectores

Esta clase es la responsable de convertir texto en vectores numéricos (embeddings), que es el primer paso crucial en cualquier sistema RAG.

-   **`__init__(self, ...)`**:
    -   Utiliza la librería `sentence-transformers` para cargar un modelo de embedding de última generación (`BAAI/bge-large-en-v1.5`).
    -   Incluye un manejo de errores robusto: si el modelo principal no se puede cargar, intenta cargar un modelo más ligero (`all-MiniLM-L6-v2`) como **fallback**, garantizando que la aplicación pueda seguir funcionando.
-   **`encode_text(self, ...)`**:
    -   Es el método principal. Recibe texto y utiliza el modelo cargado para convertirlo en un vector NumPy.
    -   Un detalle técnico clave es `normalize_embeddings=True`. Esto hace que todos los vectores tengan una longitud de 1, lo que simplifica y acelera enormemente el cálculo de similitud en la siguiente etapa con FAISS.

### 1.3. `AdvancedVectorStore`: La Base de Datos Semántica

Esta clase gestiona la colección de vectores de los documentos utilizando FAISS, una librería optimizada para búsquedas de similitud a gran escala.

-   **`__init__(self, ...)`**:
    -   Define las rutas donde se guardarán los datos de forma persistente:
        -   `faiss_index.idx`: El índice binario de FAISS.
        -   `documents.json`: Un archivo JSON que contiene el texto y los metadatos de cada chunk, en el mismo orden que en el índice FAISS.
-   **`_initialize_index(self)`**: Carga el índice y los documentos si ya existen, permitiendo que el conocimiento persista entre reinicios de la aplicación. Si no, crea un nuevo índice `faiss.IndexFlatIP`, donde "IP" significa "Inner Product", el cálculo utilizado para la similitud del coseno con vectores normalizados.
-   **`add_documents(self, ...)`**: Añade nuevos vectores al índice y los metadatos al archivo JSON, y luego guarda todo en el disco.
-   **`search(self, ...)`**:
    -   Recibe el vector de una pregunta.
    -   Utiliza `self.index.search()` para encontrar los `k` vectores más cercanos en el espacio semántico.
    -   Devuelve una lista de los chunks de documentos correspondientes y sus puntuaciones de similitud.

### 1.4. `AdvancedDocumentProcessor`: El Divisor Inteligente de Textos

Responsable de dividir los documentos largos en fragmentos (chunks) manejables y semánticamente coherentes.

-   **`chunk_text(self, ...)`**:
    -   En lugar de un corte bruto, utiliza la librería `nltk` para dividir el texto en **oraciones**.
    -   Luego, agrupa estas oraciones hasta alcanzar un tamaño de chunk predefinido (`chunk_size`).
    -   Implementa un **solapamiento (overlap)**: las últimas oraciones de un chunk se utilizan para comenzar el siguiente. Esto es crucial para no perder el contexto que podría existir en la transición entre dos chunks.

### 1.5. `AdvancedLLMService`: El Gestor de Modelos de Lenguaje

Abstrae la comunicación con los diferentes proveedores de LLM, permitiendo cambiar entre ellos fácilmente.

-   **`__init__(self, ...)`**:
    -   Se inicializa para un `backend` específico (`openrouter`, `openai` o `local`).
    -   Crea una instancia del servicio correspondiente, como `OpenRouterLLMService`.
-   **`generate_response(self, ...)`**:
    -   Construye el **prompt** final que se enviará al LLM. Este prompt incluye la pregunta del usuario y el contexto recuperado de los documentos.
    -   Delega la llamada real al servicio de LLM que fue instanciado.

### 1.6. `AdvancedRAGService`: El Orquestador Central

Esta es la clase más importante, ya que une todos los componentes anteriores para ejecutar el flujo RAG completo.

-   **`__init__(self, ...)`**: Inicializa una instancia de cada uno de los servicios auxiliares.
-   **`chat(self, ...)`**: Este es el método principal que se llama desde la interfaz de usuario.
    1.  **Contexto de Conversación:** Llama a `_build_conversation_context` para obtener las últimas interacciones del usuario.
    2.  **Búsqueda Semántica:** Llama a `_enhanced_semantic_search`. Esta función no solo busca la pregunta actual, sino que, si la pregunta es genérica (ej. "dime más"), extrae palabras clave del historial para realizar una búsqueda más relevante.
    3.  **Re-Ranking:** Llama a `_validate_relevance`. Aquí, los resultados iniciales de FAISS se pasan a un `CrossEncoder`. Este modelo es más lento pero mucho más preciso, y evalúa cada par (pregunta, chunk) para dar una puntuación de relevancia final. Solo los chunks con la puntuación más alta pasan a la siguiente fase.
    4.  **Generación de Respuesta:** Llama a `self.llm_service.generate_response` con el contexto altamente relevante y filtrado.
    5.  **Persistencia:** Llama a `_update_conversation_history` para guardar la nueva interacción, asegurando que esté disponible para futuras preguntas.

### 1.7. `OpenRouterLLMService`: La Puerta a Múltiples Modelos

Un cliente que se conecta a la API de OpenRouter, permitiendo el acceso a una gran variedad de modelos de lenguaje, muchos de ellos gratuitos.

-   **`generate_response(self, ...)`**:
    -   Construye la carga útil (payload) de la solicitud a la API, incluyendo el modelo a usar, el prompt y otros parámetros.
    -   Realiza la llamada HTTP a la API de OpenRouter y devuelve la respuesta del modelo.

### 1.8. `LanguageModel`: La Fachada Simplificada

Es la clase principal que la interfaz de usuario importa y con la que interactúa.

-   **`__init__(self, ...)`**:
    -   Inicializa todos los servicios RAG necesarios.
    -   Llama a `_sync_existing_documents`, un método importante que lee la base de datos SQLite y se asegura de que todos los documentos almacenados allí también estén indexados en FAISS, manteniendo ambos sistemas sincronizados al iniciar la aplicación.
-   **`generate_answer`, `add_to_vector_store`, etc.**: Expone los métodos principales del `AdvancedRAGService` de una manera más sencilla para que la UI los consuma.
## 2. La Interfaz de Usuario: `src/ui/streamlit_app.py`

Este archivo utiliza la librería `Streamlit` para crear una interfaz web interactiva de forma rápida. Es el punto de entrada para todas las interacciones del usuario.

### 2.1. `main_app()`: La Función Principal

Esta única función contiene toda la lógica para renderizar la página web.

-   **Líneas 26-58: Configuración e Inicialización**
    -   **Barra Lateral (`st.sidebar`)**: Se utiliza para los elementos de configuración que deben estar siempre visibles, como la selección del `backend` (local u OpenAI).
    -   **Inicialización Robusta**: El código está envuelto en bloques `try...except`. Intenta inicializar el `LanguageModel` con la configuración seleccionada. Si falla (por ejemplo, falta una clave de API), lo notifica al usuario y recurre de forma segura al modelo `local`, evitando que la aplicación se bloquee.
    -   **Inicialización del `LeccionarioRetriever`**: Se crea una instancia del gestor de la base de datos SQLite para poder interactuar con los documentos guardados.

-   **Líneas 90-91: Estructura de Pestañas (`st.tabs`)**
    -   La interfaz se organiza en pestañas para separar las diferentes funcionalidades (Chat, Cargar Documento, Historial, etc.), lo que resulta en una experiencia de usuario limpia y ordenada.

### 2.2. Pestaña "Chat Avanzado"

Es la sección más compleja y el núcleo interactivo de la aplicación.

-   **Líneas 97-106: Gestión de Estado (`st.session_state`)**
    -   Streamlit re-ejecuta el script con cada interacción. Para mantener datos como el historial de chat o el ID de la conversación actual, se utiliza `st.session_state`. El código se asegura de que estas variables se inicialicen solo la primera vez.
-   **Líneas 125-138: Controles para el Usuario**
    -   Se exponen controles como `st.checkbox` y `st.slider` que permiten al usuario final ajustar parámetros del backend (como activar la búsqueda híbrida o cambiar el `top_k`) sin tocar el código.
-   **Líneas 222-345: Lógica de Envío de Pregunta**
    -   Este bloque se ejecuta cuando el usuario hace clic en "Enviar pregunta".
    1.  **Spinner (`st.spinner`)**: Muestra un mensaje de "Procesando..." para indicar al usuario que la aplicación está trabajando.
    2.  **Filtrado (Opcional)**: Aunque el modelo avanzado no lo necesita explícitamente, el código muestra cómo se podrían filtrar documentos antes de la búsqueda (esta lógica es más relevante para modelos más simples).
    3.  **Llamada al Backend**: La línea más importante es `response = language_model.rag_service.chat(chat_message)`. Aquí es donde la interfaz delega todo el trabajo pesado al núcleo de IA.
    4.  **Actualización del Estado**: La nueva pregunta y su respuesta se añaden a `st.session_state.chat_history`.
    5.  **`st.rerun()`**: Este comando le dice a Streamlit que vuelva a ejecutar el script. Esto es crucial para que el historial de chat recién actualizado se muestre inmediatamente en la pantalla.

### 2.3. Pestaña "Cargar documento"

-   **Líneas 373-433: Flujo de Carga de Archivos**
    1.  **`st.file_uploader`**: Es el widget de Streamlit que permite al usuario seleccionar un archivo de su disco.
    2.  **Metadatos**: Se presentan campos de texto y selectores para que el usuario pueda añadir metadatos contextuales al documento (tipo, tema, fecha).
    3.  **Procesamiento**: Al hacer clic en "Procesar", el contenido del archivo se lee y se pasa a dos métodos clave:
        -   `language_model.process_document()`: Envía el documento al pipeline de IA para chunking, embedding y almacenamiento en FAISS.
        -   `doc_retriever.subir_documento()`: Guarda el texto completo y los metadatos en la base de datos SQLite.
## 3. El Gestor de Datos: `src/rag/retriever.py`

Este archivo se encarga de la capa de persistencia estructurada. Su responsabilidad es interactuar con la base de datos SQLite donde se guardan los metadatos y el contenido completo de los documentos cargados.

### 3.1. `LeccionarioRetriever`: La Clase Principal

-   **`__init__(self, ...)`**:
    -   Establece la ruta a la base de datos (`rag_docs.db`).
    -   Llama a `_init_db()` para asegurarse de que la tabla `documentos` exista.
    -   Carga inmediatamente todos los documentos existentes en la base de datos en la memoria (`self.documentos`), lo que puede ser una consideración de rendimiento si la cantidad de documentos crece mucho.
-   **`_init_db(self)`**:
    -   Utiliza `CREATE TABLE IF NOT EXISTS`, una forma segura de ejecutar el comando solo si la tabla no ha sido creada previamente.
    -   Define el esquema de la tabla, incluyendo columnas para metadatos como `nombre`, `tipo`, `fecha` y `tema`.
-   **`subir_documento(self, ...)`**:
    -   Este método es llamado por la interfaz de usuario después de que un documento ha sido procesado por el sistema de IA.
    -   Llama a `_save_doc_to_db` para ejecutar una sentencia `INSERT` de SQL, guardando el nuevo documento en la base de datos.
-   **`obtener_documentos(self)`**:
    -   Ejecuta una consulta `SELECT * FROM documentos`.
    -   Recupera todos los registros de la base de datos y los formatea como una lista de diccionarios, que es el formato que la interfaz de Streamlit espera para mostrarlos.