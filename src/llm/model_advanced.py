import openai
import os
import numpy as np
import faiss
import logging
import json
import uuid
import requests
from typing import List, Dict, Optional, Tuple, Union
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from pydantic import BaseModel
from datetime import datetime

# Cargar variables de entorno
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("llm_advanced")
fh = logging.FileHandler('server.log')
fh.setLevel(logging.DEBUG)
logger.addHandler(fh)

# Modelos de datos
class DocumentChunk(BaseModel):
    """Representa un fragmento (chunk) de un documento procesado."""
    id: str
    document_id: str
    document_title: str
    content: str
    chunk_index: int
    metadata: Optional[Dict] = None

class ChatMessage(BaseModel):
    """Representa un mensaje de chat enviado por el usuario."""
    message: str
    conversation_id: Optional[str] = None

class ChatResponse(BaseModel):
    """Representa la respuesta generada por el sistema de chat."""
    response: str
    sources: List[str]
    conversation_id: Optional[str] = None

class AdvancedEmbeddingService:
    """
    Gestiona la creación de embeddings vectoriales a partir de texto.
    Utiliza modelos de `sentence-transformers` para convertir texto en vectores numéricos
    que capturan su significado semántico.
    """
    
    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5"):
        """
        Inicializa el servicio de embeddings.

        Args:
            model_name (str): El nombre del modelo de `sentence-transformers` a utilizar.
        """
        try:
            import torch
            device = torch.device("cpu")
            self.model = SentenceTransformer(model_name, device=device)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Embedding service inicializado con el modelo: {model_name}")
        except Exception as e:
            logger.error(f"Error inicializando embedding service con {model_name}: {e}. Intentando fallback.")
            try:
                self.model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
                self.dimension = self.model.get_sentence_embedding_dimension()
                logger.info("Usando modelo fallback: all-MiniLM-L6-v2")
            except Exception as e2:
                logger.critical(f"No se pudo inicializar ningún modelo de embedding: {e2}")
                self.model = None
                self.dimension = 384  # Dimensión por defecto para evitar fallos
        
    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Codifica una cadena de texto o una lista de cadenas en embeddings vectoriales.

        Args:
            text (Union[str, List[str]]): El texto a codificar.

        Returns:
            np.ndarray: Un array de NumPy con los embeddings generados.
        """
        if isinstance(text, str):
            text = [text]
        
        if self.model is None:
            logger.error("El modelo de embeddings no está disponible.")
            return np.zeros((len(text), self.dimension))
        
        try:
            # `normalize_embeddings=True` es clave para usar búsqueda por producto interno (IP) en FAISS
            embeddings = self.model.encode(text, convert_to_tensor=False, normalize_embeddings=True)
            return embeddings
        except Exception as e:
            logger.error(f"Error al codificar el texto: {e}")
            return np.zeros((len(text), self.dimension))

class AdvancedVectorStore:
    """
    Almacén de vectores que utiliza FAISS para búsquedas de similitud eficientes.
    Persiste el índice de FAISS y los metadatos de los documentos en el disco.
    """
    
    def __init__(self, dimension: int = 1024):
        """
        Inicializa el almacén de vectores.

        Args:
            dimension (int): La dimensionalidad de los vectores de embedding.
        """
        self.index = None
        self.documents: List[DocumentChunk] = []
        self.dimension = dimension
        self.index_path = "data/vector_db/faiss_index.idx"
        self.docs_path = "data/vector_db/documents.json"
        
        os.makedirs("data/vector_db", exist_ok=True)
        self._initialize_index()
    
    def _initialize_index(self):
        """Carga un índice existente desde el disco o crea uno nuevo si no existe."""
        if os.path.exists(self.index_path) and os.path.exists(self.docs_path):
            self.load_index()
        else:
            # IndexFlatIP es eficiente para búsqueda por producto interno (coseno) con vectores normalizados.
            self.index = faiss.IndexFlatIP(self.dimension)
            self.documents = []
    
    def add_documents(self, documents: List[DocumentChunk], embeddings: np.ndarray):
        """
        Añade documentos y sus embeddings al almacén.

        Args:
            documents (List[DocumentChunk]): Lista de objetos DocumentChunk.
            embeddings (np.ndarray): Array de NumPy con los embeddings correspondientes.
        """
        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dimension)
        
        # Normaliza los embeddings a longitud 1, requisito para la búsqueda de similitud por coseno con IndexFlatIP.
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype(np.float32))
        self.documents.extend(documents)
        self.save_index()
        logger.info(f"Añadidos {len(documents)} documentos al almacén vectorial.")
    
    def search(self, query_embedding: np.ndarray, k: int = 10) -> List[Tuple[DocumentChunk, float]]:
        """
        Busca los k documentos más similares a un embedding de consulta.

        Args:
            query_embedding (np.ndarray): El embedding del texto de la consulta.
            k (int): El número de resultados a devolver.

        Returns:
            List[Tuple[DocumentChunk, float]]: Una lista de tuplas, donde cada tupla contiene
                                               el chunk de documento y su score de similitud.
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query_embedding)
        
        try:
            scores, indices = self.index.search(query_embedding, k)
        except Exception as e:
            logger.error(f"Error durante la búsqueda en FAISS: {e}")
            return []
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.documents):
                results.append((self.documents[idx], float(score)))
        
        return results
    
    def save_index(self):
        """Guarda el índice FAISS y la lista de documentos en archivos."""
        if self.index is not None:
            faiss.write_index(self.index, self.index_path)
        
        docs_data = [doc.model_dump() for doc in self.documents]
        with open(self.docs_path, 'w', encoding='utf-8') as f:
            json.dump(docs_data, f, ensure_ascii=False, indent=2)
    
    def load_index(self):
        """Carga el índice FAISS y la lista de documentos desde archivos."""
        try:
            if os.path.exists(self.index_path):
                self.index = faiss.read_index(self.index_path)
            
            if os.path.exists(self.docs_path):
                with open(self.docs_path, 'r', encoding='utf-8') as f:
                    docs_data = json.load(f)
                    self.documents = [DocumentChunk(**doc) for doc in docs_data]
                    
            logger.info(f"Almacén vectorial cargado con {len(self.documents)} documentos.")
        except Exception as e:
            logger.error(f"Error al cargar el índice: {e}")
            self._initialize_index() # Re-inicializa en caso de error
    
    def get_total_documents(self) -> int:
        """Devuelve el número total de chunks de documentos en el almacén."""
        return len(self.documents)
        
    def get_document_titles(self) -> List[str]:
        """Devuelve una lista de títulos de documentos únicos en el almacén."""
        if not self.documents:
            return []
        return list(set(doc.document_title for doc in self.documents))

class AdvancedDocumentProcessor:
    """
    Procesa texto para dividirlo en fragmentos (chunks) de manera inteligente.
    Utiliza tokenización por oraciones para evitar cortar frases a la mitad.
    """
    
    def __init__(self, chunk_size: int = 2000, chunk_overlap: int = 400):
        """
        Inicializa el procesador de documentos.

        Args:
            chunk_size (int): El tamaño máximo (en caracteres) de cada chunk.
            chunk_overlap (int): El número de caracteres a solapar entre chunks consecutivos
                                 para preservar el contexto.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Modelo para resúmenes (puede ser uno más ligero)
        self.summarizer = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    def _generate_summary(self, text: str, summary_length: int = 150) -> str:
        """Genera un resumen extractivo simple del texto."""
        from nltk.tokenize import sent_tokenize
        # Esta es una implementación placeholder. Un LLM sería mucho mejor.
        sentences = sent_tokenize(text, language='spanish')
        # Por ahora, un resumen simple con las primeras oraciones.
        summary = " ".join(sentences[:4])
        return summary[:summary_length]

    def chunk_text(self, text: str, metadata: Optional[Dict] = None) -> List[DocumentChunk]:
        """
        Divide un texto largo en una lista de DocumentChunk, incluyendo un resumen del documento.

        Args:
            text (str): El contenido del documento a dividir.
            metadata (Optional[Dict]): Metadatos asociados al documento.

        Returns:
            List[DocumentChunk]: Una lista de los chunks generados, con el resumen al principio.
        """
        import nltk
        from nltk.tokenize import sent_tokenize

        if metadata is None:
            metadata = {}

        # Asegura que el tokenizador 'punkt' de NLTK esté disponible
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        all_chunks = []
        doc_id = metadata.get('document_id', str(uuid.uuid4()))

        # 1. Generar y añadir el resumen como un chunk especial
        summary_text = self._generate_summary(text)
        summary_metadata = metadata.copy()
        summary_metadata['type'] = 'summary'
        summary_chunk = DocumentChunk(
            id=f"{doc_id}_summary",
            document_id=doc_id,
            document_title=metadata.get('document_title', 'Unknown'),
            content=f"Resumen de '{metadata.get('document_title', 'Unknown')}': {summary_text}",
            chunk_index=-1, # -1 para identificarlo como resumen
            metadata=summary_metadata
        )
        all_chunks.append(summary_chunk)

        # 2. Generar los chunks de contenido
        sentences = sent_tokenize(text, language='spanish')
        chunks = []
        current_chunk_text = ""
        chunk_index = 0
        
        for sentence in sentences:
            # Si añadir la siguiente oración excede el tamaño máximo, se crea un nuevo chunk.
            if len(current_chunk_text) + len(sentence) > self.chunk_size:
                if current_chunk_text.strip():
                    chunks.append(DocumentChunk(
                        id=f"{doc_id}_{chunk_index}",
                        content=current_chunk_text.strip(),
                        document_id=doc_id,
                        document_title=metadata.get('document_title', 'Unknown'),
                        chunk_index=chunk_index,
                        metadata=metadata
                    ))
                    chunk_index += 1
                    
                    # Implementación del solapamiento (overlap)
                    overlap_sentences = sent_tokenize(current_chunk_text, language='spanish')[-3:]
                    current_chunk_text = " ".join(overlap_sentences)
                else:
                    current_chunk_text = ""

            current_chunk_text += " " + sentence
            
        # Añadir el último chunk si queda texto
        if current_chunk_text.strip():
            chunks.append(DocumentChunk(
                id=f"{doc_id}_{chunk_index}",
                content=current_chunk_text.strip(),
                document_id=doc_id,
                document_title=metadata.get('document_title', 'Unknown'),
                chunk_index=chunk_index,
                metadata=metadata
            ))

        all_chunks.extend(chunks)
        return all_chunks

class AdvancedLLMService:
    """
    Abstrae la interacción con diferentes proveedores de Modelos de Lenguaje (LLMs).
    Soporta OpenRouter, OpenAI y un modo local simple como fallback.
    """
    
    def __init__(self, backend: str = "openrouter", model_name: str = "meta-llama/llama-3.1-405b-instruct"):
        """
        Inicializa el servicio LLM con el backend especificado.

        Args:
            backend (str): El proveedor de LLM a utilizar ('openrouter', 'openai', 'local').
            model_name (str): El identificador del modelo específico a utilizar.
        """
        self.backend = backend
        self.model_name = model_name
        
        if backend == "openrouter":
            self.llm_service = OpenRouterLLMService(model=model_name)
            logger.info(f"Servicio LLM inicializado con OpenRouter, modelo: {model_name}")
        elif backend == "openai":
            self.llm_service = self._init_openai_service()
        else:
            self.llm_service = self._init_local_service()
    
    def _init_openai_service(self):
        """Inicializa servicio OpenAI"""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.warning("No se encontró OPENAI_API_KEY, usando modelo local")
            return self._init_local_service()
        
        try:
            openai.api_key = api_key
            logger.info("LLM Service inicializado con OpenAI")
            return "openai"
        except Exception as e:
            logger.error(f"Error inicializando OpenAI: {e}")
            return self._init_local_service()
    
    def _init_local_service(self):
        """Inicializa servicio local"""
        logger.info("LLM Service inicializado con modelo local")
        return "local"
    
    def generate_response(self, query: str, context_chunks: List[DocumentChunk], conversation_history: Optional[List[Dict]] = None) -> str:
        """
        Genera una respuesta a la consulta del usuario utilizando el contexto y el historial.

        Args:
            query (str): La pregunta del usuario (que puede ser un prompt completo).
            context_chunks (List[DocumentChunk]): Los fragmentos de documento más relevantes.
            conversation_history (Optional[List[Dict]]): El historial de la conversación actual.

        Returns:
            str: La respuesta generada por el LLM.
        """
        try:
            # El 'query' ya puede ser un prompt completo, así que lo usamos directamente.
            prompt = query
            
            if self.backend == "openrouter":
                return self.llm_service.generate_response(prompt)
            elif self.backend == "openai":
                return self._openai_response(query, context, conversation_history)
            else:
                return self._local_response(query, context, conversation_history or [])
                
        except Exception as e:
            logger.error(f"Error al generar respuesta: {e}")
            return self._fallback_response(query, context)
    
    def _build_context(self, chunks: List[DocumentChunk]) -> str:
        """Construye contexto a partir de chunks"""
        if not chunks:
            return ""
        
        context_parts = []
        for i, chunk in enumerate(chunks[:5]):  # Máximo 5 chunks
            context_parts.append(f"Fragmento {i+1} (de {chunk.document_title}):\n{chunk.content}")
        
        return "\n\n".join(context_parts)
    
    def _build_user_prompt(self, query: str, context: str) -> str:
        """Construye prompt para el usuario"""
        if not context:
            return f"""Pregunta: {query}

Instrucciones: Responde de manera clara y específica. Si no tienes información suficiente, indícalo y sugiere alternativas."""

        return f"""Pregunta: {query}

Contexto de los documentos:
{context}

Instrucciones: 
1. Responde específicamente a la pregunta usando la información proporcionada
2. Si la información no es completamente relevante, indícalo
3. Proporciona una respuesta útil y bien estructurada
4. Incluye referencias a los documentos cuando sea apropiado
5. Si necesitas más información, sugiere cómo obtenerla"""
    
    def _openai_response(self, query: str, context: str, conversation_history: List[Dict]) -> str:
        """Genera respuesta usando OpenAI"""
        try:
            messages = [
                {"role": "system", "content": self._get_system_prompt()}
            ]
            
            # Agregar historial de conversación
            for msg in conversation_history[-6:]:  # Últimos 6 mensajes
                messages.append(msg)
            
            # Agregar mensaje actual
            messages.append({
                "role": "user", 
                "content": self._build_user_prompt(query, context)
            })
            
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=messages,
                max_tokens=2000,
                temperature=0.7
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error con OpenAI: {e}")
            return self._fallback_response(query, context)
    
    def _get_system_prompt(self) -> str:
        """Obtiene el prompt del sistema"""
        return """Eres un asistente experto en teología católica. Tu función es:

1. Proporcionar respuestas precisas y bien fundamentadas
2. Usar la información de los documentos proporcionados
3. Mantener un tono respetuoso y académico
4. Sugerir fuentes adicionales cuando sea necesario
5. Reconocer las limitaciones de la información disponible

Responde en español de manera clara y estructurada."""
    
    def _local_response(self, query: str, context: str, conversation_history: List[Dict]) -> str:
        """Genera respuesta usando modelo local"""
        # Respuesta mejorada para modelo local
        if "catecismo" in query.lower():
            return f"""Basándome en el Catecismo de la Iglesia Católica disponible:

**Consulta:** {query}

**Información del Catecismo:**
{context[:500]}...

**Respuesta estructurada:**
El Catecismo de la Iglesia Católica es el texto de referencia autorizado que contiene la doctrina completa de la fe católica. Para obtener información más específica, te recomiendo:

1. Consultar directamente las secciones relevantes del Catecismo
2. Buscar por términos específicos como "sacramentos", "oración", "maría", etc.
3. Consultar con un sacerdote o catequista para interpretación detallada

¿Te gustaría que busque información sobre algún tema específico del Catecismo?"""
        
        return f"""Basándome en los documentos disponibles:

**Consulta:** {query}

**Información encontrada:**
{context[:300]}...

**Análisis:**
Los documentos contienen información valiosa sobre teología católica. Para obtener respuestas más específicas, te sugiero reformular tu pregunta usando términos más precisos del Catecismo o consultar directamente con un experto en teología."""
    
    def _fallback_response(self, query: str, context: str) -> str:
        """Respuesta de fallback cuando todos los servicios fallan"""
        return f"""Lo siento, hubo un error procesando tu consulta sobre "{query}".

**Información disponible:**
{context[:200]}...

**Sugerencias:**
1. Reformula tu pregunta con términos más específicos
2. Consulta directamente el Catecismo de la Iglesia Católica
3. Busca por temas relacionados como "sacramentos", "oración", "maría"
4. Consulta con un sacerdote o catequista

¿Te gustaría intentar con una pregunta diferente?"""

class AdvancedRAGService:
    """
    Orquesta el flujo completo de Retrieval-Augmented Generation (RAG).
    
    Esta clase integra todos los demás servicios para realizar las siguientes tareas:
    1. Recibir un mensaje del usuario.
    2. Realizar una búsqueda semántica para encontrar documentos relevantes.
    3. Re-rankear los resultados para mejorar la precisión.
    4. Gestionar el historial de conversación.
    5. Llamar al servicio LLM con el contexto adecuado para generar una respuesta.
    6. Persistir la conversación.
    """
    
    def __init__(self):
        """Inicializa todos los servicios necesarios para el pipeline RAG."""
        self.embedding_service = AdvancedEmbeddingService()
        self.vector_store = AdvancedVectorStore(dimension=self.embedding_service.dimension)
        self.document_processor = AdvancedDocumentProcessor()
        self.llm_service = AdvancedLLMService()
        
        # Inicialización del modelo CrossEncoder para re-ranking.
        # Es más lento que la búsqueda vectorial pero mucho más preciso para evaluar la relevancia.
        try:
            import torch
            device = torch.device("cpu")
            self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device=device)
            logger.info("Re-ranker inicializado correctamente.")
        except Exception as e:
            logger.warning(f"No se pudo inicializar el re-ranker principal: {e}. Intentando fallback.")
            try:
                self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-2-v2', device='cpu')
                logger.info("Re-ranker de fallback inicializado.")
            except Exception as e2:
                logger.error(f"No se pudo inicializar ningún modelo de re-ranker: {e2}")
                self.reranker = None
        
        os.makedirs("data/conversations", exist_ok=True)
    
    def _load_conversation(self, conversation_id: str) -> List[Dict]:
        """Carga el historial de una conversación"""
        try:
            file_path = f"data/conversations/{conversation_id}.json"
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data.get('history', [])
            return []
        except Exception as e:
            logger.error(f"Error cargando conversación: {e}")
            return []

    def _save_conversation(self, conversation_id: str, history: List[Dict]):
        """Guarda el historial de una conversación"""
        try:
            os.makedirs("data/conversations", exist_ok=True)
            file_path = f"data/conversations/{conversation_id}.json"
            
            data = {
                "title": history[0]['content'] if history else "Conversación",
                "history": history,
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat()
            }
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
                
        except Exception as e:
            logger.error(f"Error guardando conversación: {e}")

    def _update_conversation_history(self, conversation_id: str, user_message: str, assistant_response: str):
        """Actualiza el historial de conversación"""
        try:
            history = self._load_conversation(conversation_id)
            
            # Agregar nuevos mensajes
            history.extend([
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_response}
            ])
            
            # Mantener solo los últimos 10 intercambios para evitar contextos muy largos
            if len(history) > 20:
                history = history[-20:]
            
            self._save_conversation(conversation_id, history)
            
        except Exception as e:
            logger.error(f"Error actualizando historial: {e}")

    def _rewrite_query_with_llm(self, query: str, conversation_history: List[Dict]) -> str:
        """
        Re-escribe la consulta del usuario utilizando un LLM para hacerla más clara,
        autocontenida y óptima para la búsqueda semántica.

        Args:
            query (str): La pregunta original del usuario.
            conversation_history (List[Dict]): El historial de la conversación.

        Returns:
            str: La consulta re-escrita.
        """
        if not conversation_history:
            return query

        try:
            history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in conversation_history[-6:]])
            
            rewrite_prompt = f"""Dada la siguiente conversación y una pregunta final, re-escribe la pregunta para que sea una consulta autocontenida y optimizada para una búsqueda semántica.
Expande términos clave si es necesario.

Historial de Conversación:
{history_str}

Pregunta Final: "{query}"

Consulta Optimizada:"""

            # Utilizamos el servicio LLM de OpenRouter que ya tenemos
            rewritten_query = self.llm_service.llm_service.generate_response(rewrite_prompt, max_tokens=150)
            
            # Limpieza básica de la respuesta del LLM
            rewritten_query = rewritten_query.strip().replace('"', '')
            
            logger.info(f"Consulta original: '{query}'. Consulta re-escrita: '{rewritten_query}'")
            return rewritten_query
        except Exception as e:
            logger.error(f"Error al re-escribir la consulta: {e}")
            return query # Devuelve la consulta original en caso de error

    def _classify_intent(self, query: str) -> str:
        """
        Clasifica la intención del usuario usando un LLM.

        Args:
            query (str): La pregunta del usuario.

        Returns:
            str: La categoría de la intención.
        """
        # Verificar primero si es una consulta sobre leccionario
        query_lower = query.lower()
        if "lectura del dia" in query_lower or "evangelio del dia" in query_lower or "lectura de hoy" in query_lower or "evangelio de hoy" in query_lower:
            return "leccionario"
            
        try:
            intent_prompt = f"""Tu tarea es clasificar la pregunta de un usuario en una de las siguientes categorías: [saludo, pregunta_informativa, peticion_de_resumen, pregunta_sobre_capacidades].
Responde únicamente con la palabra de la categoría, en minúsculas. No añadas explicaciones.

Pregunta: "{query}"
Categoría:"""
            
            # Usar el servicio LLM para la clasificación
            intent = self.llm_service.llm_service.generate_response(intent_prompt, max_tokens=20)
            intent = intent.strip().lower().replace('"', '')
            
            # Validar que la intención sea una de las esperadas
            if intent in ["saludo", "pregunta_informativa", "peticion_de_resumen", "pregunta_sobre_capacidades"]:
                logger.info(f"Intención clasificada como: '{intent}'")
                return intent
            else:
                logger.warning(f"Intención no reconocida '{intent}', se usará 'pregunta_informativa'")
                return "pregunta_informativa"
        except Exception as e:
            logger.error(f"Error al clasificar la intención: {e}")
            return "pregunta_informativa" # Default a la intención principal

    def chat(self, message: ChatMessage) -> ChatResponse:
        """
        Procesa un mensaje de chat entrante y devuelve la respuesta del sistema.

        Este es el método principal que ejecuta el pipeline RAG completo.

        Args:
            message (ChatMessage): El mensaje del usuario, incluyendo un ID de conversación opcional.

        Returns:
            ChatResponse: La respuesta del sistema, incluyendo las fuentes utilizadas.
        """
        try:
            conversation_id = message.conversation_id or str(uuid.uuid4())
            conversation_history = self._load_conversation(conversation_id)

            # --- Agente de Intenciones ---
            intent = self._classify_intent(message.message)

            if intent == "saludo":
                response = "¡Hola! Soy un asistente de teología católica. ¿En qué puedo ayudarte hoy?"
                self._update_conversation_history(conversation_id, message.message, response)
                return ChatResponse(response=response, sources=[], conversation_id=conversation_id)
            
            if intent == "pregunta_sobre_capacidades":
                response = "Soy un sistema RAG avanzado especializado en teología católica. Puedo responder preguntas basadas en documentos como el Catecismo, la Suma Teológica y otros textos que se hayan cargado. También puedo recordar el contexto de nuestra conversación para responder preguntas de seguimiento."
                self._update_conversation_history(conversation_id, message.message, response)
                return ChatResponse(response=response, sources=[], conversation_id=conversation_id)
            
            if intent == "leccionario":
                response = self._handle_leccionario_query(message.message)
                self._update_conversation_history(conversation_id, message.message, response)
                return ChatResponse(response=response, sources=["LECCIONARIO-2025 (ID: 9)"], conversation_id=conversation_id)

            # Re-escribir la consulta del usuario para mejorar la búsqueda (solo para intenciones informativas)
            if intent == "pregunta_informativa" or intent == "peticion_de_resumen":
                 rewritten_query = self._rewrite_query_with_llm(message.message, conversation_history)
            else:
                 rewritten_query = message.message
            
            # Construir contexto de conversación
            conversation_context = self._build_conversation_context(conversation_id)
            
            # Búsqueda semántica mejorada con filtros de relevancia
            search_results = self._enhanced_semantic_search(
                rewritten_query,
                conversation_context,
                min_relevance_score=0.5  # Umbral más bajo para ser más inclusivo
            )
            
            if not search_results:
                response = self._generate_no_results_response(message.message)
                self._update_conversation_history(conversation_id, message.message, response)
                return ChatResponse(
                    response=response,
                    sources=[],
                    conversation_id=conversation_id
                )
            
            # Validar relevancia de los resultados
            relevant_results = self._validate_relevance(
                rewritten_query,
                search_results,
                min_relevance_threshold=0.3  # Umbral más bajo para capturar más información
            )
            
            if not relevant_results:
                response = self._generate_low_relevance_response(message.message)
                self._update_conversation_history(conversation_id, message.message, response)
                return ChatResponse(
                    response=response,
                    sources=[],
                    conversation_id=conversation_id
                )

            # --- Recuperación Jerárquica ---
            # 1. Obtener los IDs de los documentos de los chunks relevantes
            doc_ids = list(set([res[0].document_id for res in relevant_results]))
            
            # 2. Buscar los chunks de resumen para esos documentos
            summary_chunks = []
            for doc_id in doc_ids:
                # Una búsqueda específica para el chunk de resumen
                summary_search_embedding = self.embedding_service.encode_text(f"resumen del documento {doc_id}")
                summaries = self.vector_store.search(summary_search_embedding, k=5)
                for summary_chunk, score in summaries:
                    if summary_chunk.document_id == doc_id and summary_chunk.metadata.get('type') == 'summary':
                        summary_chunks.append((summary_chunk, 1.0)) # Score alto para priorizar
                        break # Encontramos el resumen para este doc_id

            # Combinar resultados relevantes con resúmenes
            final_context_results = relevant_results + summary_chunks
            # Eliminar duplicados si los hubiera
            seen_ids = set()
            unique_final_results = []
            for chunk, score in final_context_results:
                if chunk.id not in seen_ids:
                    unique_final_results.append((chunk, score))
                    seen_ids.add(chunk.id)

            # Ordenar por score
            unique_final_results.sort(key=lambda x: x[1], reverse=True)


            # Construir prompt mejorado con contexto, usando la consulta re-escrita
            final_prompt = self._build_enhanced_prompt(
                rewritten_query,
                unique_final_results,
                conversation_context
            )

            # Modificar el prompt si la intención es resumir
            if intent == "peticion_de_resumen":
                final_prompt += "\n\nInstrucción Adicional: El usuario ha pedido un resumen. Sintetiza la información recuperada en un formato claro y conciso."
            
            # Generar respuesta usando el LLM service
            try:
                # Usar el método generate_response del LLM service
                # El contexto debe venir de los resultados únicos que incluyen los resúmenes
                context_chunks = [result[0] for result in unique_final_results]
                response = self.llm_service.generate_response(
                    final_prompt, # Pasamos el prompt final y completo
                    context_chunks,
                    self._load_conversation(conversation_id)
                )
            except Exception as e:
                logger.error(f"Error generando respuesta con LLM: {e}")
                response = self._generate_improved_fallback_response(message.message, relevant_results)
            
            # Validar calidad de la respuesta
            if self._is_response_adequate(response, message.message):
                sources = list(set([result[0].document_title for result in relevant_results]))
                self._update_conversation_history(conversation_id, message.message, response)
                return ChatResponse(
                    response=response,
                    sources=sources,
                    conversation_id=conversation_id
                )
            else:
                response = self._generate_improved_fallback_response(message.message, relevant_results)
                sources = list(set([result[0].document_title for result in relevant_results]))
                self._update_conversation_history(conversation_id, message.message, response)
                return ChatResponse(
                    response=response,
                    sources=sources,
                    conversation_id=conversation_id
                )
                
        except Exception as e:
            logger.error(f"Error en chat: {e}")
            response = "Lo siento, hubo un error procesando tu pregunta. ¿Podrías reformularla?"
            conversation_id = message.conversation_id or str(uuid.uuid4())
            try:
                self._update_conversation_history(conversation_id, message.message, response)
            except:
                pass  # Si falla el guardado, continuamos
            return ChatResponse(
                response=response,
                sources=[],
                conversation_id=conversation_id
            )

    def _enhanced_semantic_search(self, query: str, context: str, min_relevance_score: float = 0.6) -> List[Tuple[DocumentChunk, float]]:
        """Búsqueda semántica mejorada con contexto de conversación"""
        try:
            # Verificar si es una consulta genérica que necesita contexto
            if self._is_generic_query(query) and context.strip():
                # Para consultas genéricas, extraer palabras clave del contexto de conversación
                context_keywords = self._extract_context_keywords(context)
                if context_keywords:
                    # Buscar con las palabras clave extraídas del contexto
                    context_query = " ".join(context_keywords)
                    context_embedding = self.embedding_service.encode_text(context_query)
                    results = self.vector_store.search(context_embedding, k=15)
                    logger.info(f"Búsqueda con contexto para consulta genérica: '{query}' usando keywords: {context_keywords}")
                else:
                    # Fallback: buscar con el contexto completo
                    context_embedding = self.embedding_service.encode_text(context)
                    results = self.vector_store.search(context_embedding, k=15)
                    logger.info(f"Búsqueda con contexto completo para consulta genérica: '{query}'")
            else:
                # Búsqueda normal con la consulta
                query_embedding = self.embedding_service.encode_text(query)
                results = self.vector_store.search(query_embedding, k=10)
                
                # Si hay contexto, también buscar términos relacionados
                if context.strip():
                    # Extraer palabras clave del contexto
                    context_keywords = self._extract_context_keywords(context)
                    
                    # Buscar también con términos del contexto
                    if context_keywords:
                        context_query = " ".join(context_keywords[:5])  # Máximo 5 palabras clave
                        context_embedding = self.embedding_service.encode_text(context_query)
                        context_results = self.vector_store.search(context_embedding, k=10)
                        
                        # Combinar resultados
                        all_results = results + context_results
                        
                        # Eliminar duplicados y ordenar por score
                        seen = set()
                        unique_results = []
                        for result in all_results:
                            if result[0].id not in seen:
                                seen.add(result[0].id)
                                unique_results.append(result)
                        
                        results = sorted(unique_results, key=lambda x: x[1], reverse=True)[:15]
            
            # Filtrar por score mínimo
            filtered_results = [
                result for result in results 
                if result[1] >= min_relevance_score
            ]
            
            # Si no hay resultados con score alto, buscar con umbral más bajo
            if not filtered_results and results:
                filtered_results = results[:3]  # Tomar los 3 mejores aunque tengan score bajo
            
            return filtered_results
            
        except Exception as e:
            logger.error(f"Error en búsqueda semántica: {e}")
            return []
    
    def _extract_context_keywords(self, context: str) -> List[str]:
        """Extrae palabras clave relevantes del contexto de conversación"""
        try:
            # Palabras clave teológicas importantes
            theological_keywords = [
                "bautismo", "eucaristía", "eucaristia", "sacramento", "sacramentos",
                "maría", "maria", "virgen", "trinidad", "iglesia", "papa", "oración", "oracion",
                "confesión", "confesion", "misa", "pecado", "gracia", "salvación", "salvacion",
                "cristo", "jesús", "jesus", "espíritu", "espiritu", "santo", "padre", "hijo",
                "comunión", "comunion", "transustanciación", "transustanciacion"
            ]
            
            # Palabras de stop que no queremos
            stop_words = [
                "qué", "que", "cuál", "cual", "cómo", "como", "dónde", "donde", "cuándo", "cuando",
                "por", "para", "con", "sin", "sobre", "bajo", "entre", "desde", "hasta",
                "más", "mas", "menos", "muy", "poco", "mucho", "todo", "nada", "algo",
                "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas",
                "pregunta", "respuesta", "usuario", "asistente", "fragmento", "documento",
                "significado", "significa", "significan", "significados", "significativas",
                "según", "segun", "según", "segun", "según", "segun", "según", "segun",
                "puede", "pueden", "pueden", "puede", "pueden", "pueden", "puede", "pueden",
                "varias", "varios", "varias", "varios", "varias", "varios", "varias", "varios",
                "maneras", "manera", "maneras", "manera", "maneras", "manera", "maneras", "manera",
                "fragmentos", "fragmento", "fragmentos", "fragmento", "fragmentos", "fragmento",
                "proporcionados", "proporcionado", "proporcionados", "proporcionado",
                "entenderse", "entender", "entenderse", "entender", "entenderse", "entender",
                "comunión", "comunion", "muerte", "muerte", "muerte", "muerte", "muerte", "muerte",
                "agua", "mar", "simboliza", "simboliza", "simboliza", "simboliza", "simboliza",
                "renacimiento", "renacimiento", "renacimiento", "renacimiento", "renacimiento",
                "liberación", "liberacion", "liberación", "liberacion", "liberación", "liberacion",
                "instigador", "instigador", "instigador", "instigador", "instigador", "instigador",
                "diablo", "diablo", "diablo", "diablo", "diablo", "diablo", "diablo", "diablo",
                "rito", "rito", "rito", "rito", "rito", "rito", "rito", "rito", "rito", "rito",
                "exorcismos", "exorcismos", "exorcismos", "exorcismos", "exorcismos", "exorcismos",
                "candidato", "candidato", "candidato", "candidato", "candidato", "candidato",
                "poder", "poder", "poder", "poder", "poder", "poder", "poder", "poder", "poder",
                "nacimiento", "nacimiento", "nacimiento", "nacimiento", "nacimiento", "nacimiento",
                "vida", "vida", "vida", "vida", "vida", "vida", "vida", "vida", "vida", "vida",
                "nueva", "nueva", "nueva", "nueva", "nueva", "nueva", "nueva", "nueva", "nueva",
                "comienzo", "comienzo", "comienzo", "comienzo", "comienzo", "comienzo", "comienzo",
                "necesario", "necesario", "necesario", "necesario", "necesario", "necesario",
                "incorporación", "incorporacion", "incorporación", "incorporacion", "incorporación",
                "persona", "persona", "persona", "persona", "persona", "persona", "persona", "persona",
                "miembro", "miembro", "miembro", "miembro", "miembro", "miembro", "miembro",
                "comunidad", "comunidad", "comunidad", "comunidad", "comunidad", "comunidad",
                "bautizado", "bautizado", "bautizado", "bautizado", "bautizado", "bautizado",
                "recibe", "recibe", "recibe", "recibe", "recibe", "recibe", "recibe", "recibe",
                "carácter", "caracter", "carácter", "caracter", "carácter", "caracter", "carácter",
                "sacramental", "sacramental", "sacramental", "sacramental", "sacramental",
                "consagra", "consagra", "consagra", "consagra", "consagra", "consagra", "consagra",
                "culto", "culto", "culto", "culto", "culto", "culto", "culto", "culto", "culto",
                "religioso", "religioso", "religioso", "religioso", "religioso", "religioso",
                "cristiano", "cristiano", "cristiano", "cristiano", "cristiano", "cristiano",
                "sello", "sello", "sello", "sello", "sello", "sello", "sello", "sello", "sello",
                "eterna", "eterna", "eterna", "eterna", "eterna", "eterna", "eterna", "eterna",
                "considerado", "considerado", "considerado", "considerado", "considerado",
                "fiel", "fiel", "fiel", "fiel", "fiel", "fiel", "fiel", "fiel", "fiel", "fiel",
                "guarda", "guarda", "guarda", "guarda", "guarda", "guarda", "guarda", "guarda",
                "hasta", "hasta", "hasta", "hasta", "hasta", "hasta", "hasta", "hasta", "hasta",
                "fin", "fin", "fin", "fin", "fin", "fin", "fin", "fin", "fin", "fin", "fin",
                "morir", "morir", "morir", "morir", "morir", "morir", "morir", "morir", "morir",
                "marcado", "marcado", "marcado", "marcado", "marcado", "marcado", "marcado",
                "signo", "signo", "signo", "signo", "signo", "signo", "signo", "signo", "signo",
                "fe", "fe", "fe", "fe", "fe", "fe", "fe", "fe", "fe", "fe", "fe", "fe", "fe",
                "espera", "espera", "espera", "espera", "espera", "espera", "espera", "espera",
                "visión", "vision", "visión", "vision", "visión", "vision", "visión", "vision",
                "bienaventurada", "bienaventurada", "bienaventurada", "bienaventurada",
                "dios", "dios", "dios", "dios", "dios", "dios", "dios", "dios", "dios", "dios",
                "resumen", "resumen", "resumen", "resumen", "resumen", "resumen", "resumen",
                "simboliza", "simboliza", "simboliza", "simboliza", "simboliza", "simboliza",
                "renacimiento", "renacimiento", "renacimiento", "renacimiento", "renacimiento",
                "liberación", "liberacion", "liberación", "liberacion", "liberación", "liberacion",
                "nacimiento", "nacimiento", "nacimiento", "nacimiento", "nacimiento", "nacimiento",
                "incorporación", "incorporacion", "incorporación", "incorporacion", "incorporación",
                "referencias", "referencias", "referencias", "referencias", "referencias",
                "fragmento", "fragmento", "fragmento", "fragmento", "fragmento", "fragmento"
            ]
            
            # Convertir a minúsculas y dividir en palabras
            words = context.lower().split()
            
            # Filtrar palabras relevantes
            relevant_words = []
            seen_words = set()  # Para evitar duplicados
            
            for word in words:
                # Limpiar la palabra de puntuación
                clean_word = ''.join(c for c in word if c.isalnum())
                
                # Verificar si es una palabra clave teológica o una palabra significativa
                if (clean_word in theological_keywords and clean_word not in seen_words):
                    relevant_words.append(clean_word)
                    seen_words.add(clean_word)
                elif (len(clean_word) > 4 and clean_word not in stop_words and 
                      clean_word.isalpha() and clean_word not in seen_words):
                    relevant_words.append(clean_word)
                    seen_words.add(clean_word)
            
            # Priorizar palabras clave teológicas
            theological_found = [w for w in relevant_words if w in theological_keywords]
            other_words = [w for w in relevant_words if w not in theological_keywords]
            
            # Combinar: primero teológicas, luego otras (máximo 8 total)
            result = theological_found + other_words
            return result[:8]
            
        except Exception as e:
            logger.error(f"Error extrayendo palabras clave: {e}")
            return []
    
    def _is_generic_query(self, query: str) -> bool:
        """Determina si una consulta es genérica y necesita contexto"""
        generic_terms = [
            "amplía", "amplia", "ampliar", "explícame", "explicame", "explicar",
            "dime más", "dime mas", "más información", "mas informacion",
            "continúa", "continua", "sigue", "más detalles", "mas detalles",
            "desarrolla", "profundiza", "extiende", "expande", "elabora",
            "más sobre", "mas sobre", "más acerca", "mas acerca"
        ]
        
        query_lower = query.lower()
        return any(term in query_lower for term in generic_terms)

    def _validate_relevance(self, query: str, results: List[Tuple[DocumentChunk, float]], min_relevance_threshold: float = 0.5) -> List[Tuple[DocumentChunk, float]]:
        """Valida la relevancia de los resultados usando el re-ranker"""
        try:
            if not results:
                return []
            
            # Usar CrossEncoder para re-ranking de relevancia
            query_texts = [result[0].content for result in results]
            relevance_scores = self.reranker.predict([(query, text) for text in query_texts])
            
            # Filtrar por relevancia
            relevant_results = []
            for i, result in enumerate(results):
                if relevance_scores[i] >= min_relevance_threshold:
                    relevant_results.append((result[0], relevance_scores[i]))
            
            # Ordenar por relevancia
            relevant_results.sort(key=lambda x: x[1], reverse=True)
            
            return relevant_results[:5]  # Máximo 5 resultados relevantes
            
        except Exception as e:
            logger.error(f"Error validando relevancia: {e}")
            return results[:3]  # Fallback: tomar los primeros 3

    def _is_response_adequate(self, response: str, query: str) -> bool:
        """Valida si la respuesta es adecuada para la pregunta"""
        # Verificar que la respuesta no sea genérica
        generic_phrases = [
            "no tengo información específica",
            "consulta el catecismo",
            "cargar documentos adicionales",
            "no encontré información relevante"
        ]
        
        response_lower = response.lower()
        is_generic = any(phrase in response_lower for phrase in generic_phrases)
        
        # Verificar que la respuesta tenga contenido sustancial
        has_content = len(response.strip()) > 100
        
        return has_content and not is_generic

    def _generate_no_results_response(self, query: str) -> str:
        """Genera respuesta cuando no hay resultados con interpretación inteligente del lenguaje"""
        query_lower = query.lower()
        
        # Detectar tipo de pregunta y proporcionar respuestas específicas
        if any(word in query_lower for word in ['mariología', 'maría', 'virgen']):
            return f"""No encontré información específica sobre mariología en los documentos cargados.

**Información disponible sobre María:**
- El Catecismo de la Iglesia Católica contiene información sobre la Virgen María
- La Suma Teológica de Santo Tomás aborda aspectos mariológicos
- El documento de Rosino Gibellini puede contener referencias históricas

**Sugerencias para encontrar información:**
1. Busca por términos específicos: "Inmaculada Concepción", "Asunción", "Madre de Dios"
2. Consulta directamente el Catecismo de la Iglesia Católica (documento disponible)
3. Busca por "María" o "Virgen" en lugar de "mariología"

**Documentos disponibles:**
- Catecismo de la Iglesia Católica
- Suma Teológica  
- Leccionario Completo
- Teología del Siglo XX (Rosino Gibellini)

¿Te gustaría que busque información sobre algún aspecto específico de María?"""

        elif any(word in query_lower for word in ['sacramentos', 'sacramento']):
            return f"""No encontré información específica sobre "{query}" en los documentos cargados.

**Información disponible sobre sacramentos:**
- El Catecismo de la Iglesia Católica contiene información detallada sobre los 7 sacramentos
- La Suma Teológica aborda aspectos teológicos de los sacramentos

**Busca por sacramentos específicos:**
- "Bautismo" o "bautizar"
- "Eucaristía" o "comunión"
- "Confesión" o "penitencia"
- "Confirmación"
- "Matrimonio"
- "Orden sacerdotal"
- "Unción de enfermos"

**Documentos disponibles:**
- Catecismo de la Iglesia Católica (contiene información completa sobre sacramentos)
- Suma Teológica
- Leccionario Completo
- Teología del Siglo XX

¿Te gustaría que busque información sobre algún sacramento específico?"""

        elif any(word in query_lower for word in ['trinidad', 'trinitario']):
            return f"""No encontré información específica sobre "{query}" en los documentos cargados.

**Información disponible sobre la Trinidad:**
- El Catecismo de la Iglesia Católica contiene la doctrina trinitaria
- La Suma Teológica de Santo Tomás aborda profundamente este tema

**Busca por términos relacionados:**
- "Padre, Hijo y Espíritu Santo"
- "Dios Padre"
- "Jesucristo" o "Cristo"
- "Espíritu Santo"
- "Un solo Dios en tres personas"

**Documentos disponibles:**
- Catecismo de la Iglesia Católica (contiene la doctrina trinitaria)
- Suma Teológica (tratado sobre Dios)
- Leccionario Completo
- Teología del Siglo XX

¿Te gustaría que busque información sobre algún aspecto específico de la Trinidad?"""

        else:
            return f"""No encontré información específica sobre "{query}" en los documentos cargados.

**Documentos disponibles:**
- Catecismo de la Iglesia Católica (doctrina católica completa)
- Suma Teológica (teología sistemática)
- Leccionario Completo (lecturas bíblicas)
- Teología del Siglo XX (historia y evolución teológica)

**Sugerencias:**
1. Reformula tu pregunta usando términos más específicos
2. Busca por temas relacionados (ej: "eucaristía", "bautismo", "maría", "trinidad")
3. Usa sinónimos o términos alternativos
4. Consulta directamente el Catecismo de la Iglesia Católica

**Ejemplos de búsquedas que funcionan:**
- "¿Qué es la Eucaristía?"
- "¿Qué dice el Catecismo sobre María?"
- "¿Cómo explica Santo Tomás la existencia de Dios?"
- "¿Qué es la secularización según Rosino Gibellini?"

¿Te gustaría intentar con una pregunta más específica?"""

    def _generate_low_relevance_response(self, query: str) -> str:
        """Genera respuesta cuando los resultados tienen baja relevancia"""
        query_lower = query.lower()
        
        # Detectar tipo de pregunta y proporcionar sugerencias específicas
        if any(word in query_lower for word in ['mariología', 'maría', 'virgen']):
            return f"""Encontré información en los documentos, pero no parece ser muy relevante para tu pregunta sobre mariología.

**Posibles causas:**
- El término "mariología" es muy específico y académico
- La información sobre María está dispersa en diferentes secciones

**Intenta con estos términos más específicos:**
- "María" o "Virgen María"
- "Inmaculada Concepción"
- "Asunción de María"
- "Madre de Dios"
- "María en el Catecismo"
- "Virgen en la Suma Teológica"

**Documentos que contienen información sobre María:**
- Catecismo de la Iglesia Católica (secciones sobre María)
- Suma Teológica (referencias mariológicas)
- Leccionario (fiestas marianas)

¿Quieres que busque información usando alguno de estos términos más específicos?"""

        elif any(word in query_lower for word in ['sacramentos', 'sacramento']):
            return f"""Encontré información en los documentos, pero no parece ser muy relevante para tu pregunta sobre sacramentos.

**Intenta buscar sacramentos específicos:**
- "Bautismo" o "bautizar"
- "Eucaristía" o "comunión"
- "Confesión" o "penitencia"
- "Confirmación"
- "Matrimonio"
- "Orden sacerdotal"
- "Unción de enfermos"

**O busca por temas relacionados:**
- "Los siete sacramentos"
- "Sacramentos de iniciación"
- "Sacramentos de curación"
- "Sacramentos de servicio"

**Documentos con información sacramental:**
- Catecismo de la Iglesia Católica (parte sobre sacramentos)
- Suma Teológica (tratados sacramentales)

¿Te gustaría que busque información sobre algún sacramento específico?"""

        else:
            return f"""Encontré información en los documentos, pero no parece ser muy relevante para tu pregunta sobre "{query}".

**Posibles causas:**
- El término específico no está en los documentos
- La información está en un contexto diferente
- Necesitas usar sinónimos o términos relacionados

**Intenta reformular tu pregunta:**
- Usa términos más específicos del Catecismo
- Busca por conceptos relacionados
- Usa sinónimos o términos alternativos

**Ejemplos de búsquedas efectivas:**
- En lugar de "mariología", prueba: "María", "Virgen", "Madre de Dios"
- En lugar de "sacramentos", prueba: "bautismo", "eucaristía", "confesión"
- En lugar de "trinidad", prueba: "Padre, Hijo y Espíritu Santo"

¿Quieres intentar con una pregunta más específica?"""

    def _generate_improved_fallback_response(self, query: str, results: List[Tuple[DocumentChunk, float]]) -> str:
        """Genera respuesta mejorada cuando la respuesta no es adecuada"""
        # Extraer información útil de los resultados
        useful_info = []
        for result in results[:3]:
            text = result[0].content
            if len(text) > 50:  # Solo fragmentos sustanciales
                useful_info.append(text[:200] + "...")
        
        if useful_info:
            return f"""Basándome en los documentos disponibles, aquí tienes información relacionada con "{query}":

{chr(10).join([f"• {info}" for info in useful_info])}

**Nota:** Esta información puede no responder completamente tu pregunta. Te sugiero:
1. Reformular la pregunta con términos más específicos
2. Buscar en el Catecismo de la Iglesia Católica
3. Consultar con un sacerdote o catequista para información más detallada"""
        else:
            return self._generate_no_results_response(query)

    def _build_enhanced_prompt(self, query: str, results: List[Tuple[DocumentChunk, float]], context: str) -> str:
        """Construye un prompt mejorado con contexto y validación"""
        # Extraer información relevante
        relevant_texts = []
        for result in results:
            text = result[0].content
            score = result[1]
            if score > 0.5:  # Solo textos con buena relevancia
                relevant_texts.append(text)
        
        # Construir contexto de conversación más claro
        conversation_context = ""
        if context.strip():
            conversation_context = f"""
**CONTEXTO DE CONVERSACIÓN ANTERIOR:**
{context}

**IMPORTANTE:** Si la pregunta actual se refiere a algo mencionado anteriormente (como "amplía", "explícame más", "dime más sobre"), debes continuar y expandir la información de la conversación anterior. No trates cada pregunta como independiente."""
        
        if not relevant_texts:
            return f"""Pregunta: {query}{conversation_context}

Instrucciones: 
1. Responde de manera clara y específica
2. Si la pregunta se refiere a algo anterior, continúa y expande esa información
3. Si la información disponible no es relevante, indícalo claramente y sugiere alternativas
4. Mantén el contexto de la conversación"""

        context_text = "\n\n".join(relevant_texts)
        
        return f"""Pregunta: {query}{conversation_context}

**INFORMACIÓN RELEVANTE DE LOS DOCUMENTOS:**
{context_text}

**INSTRUCCIONES ESPECÍFICAS:**
1. Responde específicamente a la pregunta usando la información proporcionada
2. Si la pregunta se refiere a algo mencionado anteriormente, continúa y expande esa información
3. Mantén el contexto de la conversación - no trates cada pregunta como independiente
4. Proporciona una respuesta útil y bien estructurada
5. Si la información no es completamente relevante, indícalo
6. No uses frases genéricas como "consulta el catecismo" a menos que sea necesario
7. Si la pregunta es "amplía", "explícame más", o similar, expande la información anterior"""

    def _build_conversation_context(self, conversation_id: Optional[str]) -> str:
        """Construye el contexto de conversación a partir del historial."""
        if not conversation_id:
            return ""

        conversation_history = self._load_conversation(conversation_id)
        if not conversation_history:
            return ""

        # Tomar solo los últimos 4 intercambios para mantener el contexto relevante
        recent_history = conversation_history[-8:]  # 4 intercambios (8 mensajes)
        
        context_parts = []
        for i, msg in enumerate(recent_history):
            if msg['role'] == 'user':
                context_parts.append(f"**Pregunta {len(context_parts)//2 + 1}:** {msg['content']}")
            elif msg['role'] == 'assistant':
                # Resumir respuestas largas para mantener el contexto manejable
                response = msg['content']
                if len(response) > 300:
                    response = response[:300] + "..."
                context_parts.append(f"**Respuesta {len(context_parts)//2}:** {response}")

        return "\n\n".join(context_parts)

    def add_document(self, text: str, metadata: Optional[Dict] = None) -> bool:
        try:
            if metadata is None:
                metadata = {
                    'document_id': str(uuid.uuid4()),
                    'document_title': 'Documento sin título',
                    'uploaded_at': datetime.now().isoformat()
                }
            
            chunks = self.document_processor.chunk_text(text, metadata)
            if not chunks:
                logger.warning("No se generaron chunks válidos")
                return False

            chunk_texts = [chunk.content for chunk in chunks]
            embeddings = self.embedding_service.encode_text(chunk_texts)

            self.vector_store.add_documents(chunks, embeddings)
            
            logger.info(f"Documento '{metadata.get('document_title', 'Unknown')}' procesado correctamente")
            return True
            
        except Exception as e:
            logger.error(f"Error procesando documento: {e}")
            return False

    def get_conversations(self) -> List[Dict]:
        conversations = []
        conversations_dir = "data/conversations"
        
        if not os.path.exists(conversations_dir):
            return conversations
            
        for filename in os.listdir(conversations_dir):
            if filename.endswith(".json"):
                file_path = os.path.join(conversations_dir, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        title = "Conversación sin título"
                        if isinstance(data, dict):
                            title = data.get("title", title)
                        elif isinstance(data, list) and data:
                            title = data[0].get('content', title)
                            
                        conversations.append({
                            "id": filename.replace(".json", ""),
                            "title": title,
                            "created_at": data.get("created_at", ""),
                            "updated_at": data.get("updated_at", "")
                        })
                except Exception as e:
                    logger.error(f"Error cargando conversación {filename}: {e}")
                    
        return conversations
    
    def _handle_leccionario_query(self, query: str) -> str:
        """
        Maneja consultas específicas sobre el leccionario.
        Busca en el documento del leccionario por fecha.
        """
        try:
            import sqlite3
            import re
            from datetime import datetime
            
            # Extraer fecha de la consulta
            fecha_dd_mm_aaaa, fecha_leccionario = self._extract_date_from_query(query)
            if not fecha_dd_mm_aaaa or not fecha_leccionario:
                return "Por favor, especifica una fecha para buscar la lectura. Ejemplo: 'Lectura del día hoy', 'Evangelio del día 12/01/2025' o 'Lectura de mañana'"
            
            # Conectar a la base de datos
            conn = sqlite3.connect("rag_docs.db")
            cursor = conn.cursor()
            
            # Buscar en el documento ID 9 (LECCIONARIO-2025.docx)
            cursor.execute("SELECT contenido FROM documentos WHERE id = 9")
            result = cursor.fetchone()
            
            conn.close()
            
            if not result or len(result[0]) < 10:
                return "No se encontró el documento del Leccionario 2025 (ID: 9) en la base de datos o está vacío."
            
            contenido = result[0]
            
            # Buscar la fecha en el contenido usando el formato dd/mm/aaaa
            lectura_encontrada = self._search_date_in_leccionario(contenido, fecha_dd_mm_aaaa)
            
            if lectura_encontrada:
                return f"**📖 Lectura del día {fecha_dd_mm_aaaa} ({fecha_leccionario}):**\n\n{lectura_encontrada}"
            else:
                return f"No se encontró información para la fecha {fecha_dd_mm_aaaa} en el Leccionario 2025."
                
        except Exception as e:
            logger.error(f"Error manejando consulta de leccionario: {e}")
            return "Hubo un error al buscar en el leccionario. Por favor, intenta nuevamente."
    
    def _extract_date_from_query(self, query: str) -> tuple:
        """
        Extrae la fecha de la consulta del usuario.
        Retorna una tupla (fecha_formato_dd_mm_aaaa, fecha_formato_leccionario)
        """
        import re
        from datetime import datetime, timedelta
        
        query_lower = query.lower()
        
        # Manejar fechas relativas
        if "hoy" in query_lower:
            fecha_obj = datetime.now()
        elif "ayer" in query_lower:
            fecha_obj = datetime.now() - timedelta(days=1)
        elif "mañana" in query_lower:
            fecha_obj = datetime.now() + timedelta(days=1)
        else:
            fecha_obj = None
        
        if fecha_obj:
            fecha_dd_mm_aaaa = fecha_obj.strftime("%d/%m/%Y")
            meses_nombres = {
                '01': 'enero', '02': 'febrero', '03': 'marzo', '04': 'abril',
                '05': 'mayo', '06': 'junio', '07': 'julio', '08': 'agosto',
                '09': 'septiembre', '10': 'octubre', '11': 'noviembre', '12': 'diciembre'
            }
            mes_nombre = meses_nombres.get(fecha_obj.strftime("%m"), 'enero')
            fecha_leccionario = f"{fecha_obj.day} de {mes_nombre}"
            return (fecha_dd_mm_aaaa, fecha_leccionario)
        
        # Patrones para diferentes formatos de fecha
        patterns = [
            r'(\d{1,2})\s+de\s+(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)',
            r'(\d{1,2})/(\d{1,2})/(\d{4})',
            r'(\d{1,2})-(\d{1,2})-(\d{4})',
            r'(\d{4})-(\d{1,2})-(\d{1,2})'
        ]
        
        meses = {
            'enero': '01', 'febrero': '02', 'marzo': '03', 'abril': '04',
            'mayo': '05', 'junio': '06', 'julio': '07', 'agosto': '08',
            'septiembre': '09', 'octubre': '10', 'noviembre': '11', 'diciembre': '12'
        }
        
        meses_nombres = {
            '01': 'enero', '02': 'febrero', '03': 'marzo', '04': 'abril',
            '05': 'mayo', '06': 'junio', '07': 'julio', '08': 'agosto',
            '09': 'septiembre', '10': 'octubre', '11': 'noviembre', '12': 'diciembre'
        }
        
        # Buscar patrón "día mes"
        match = re.search(patterns[0], query_lower)
        if match:
            dia = match.group(1)
            mes_nombre = match.group(2)
            mes = meses[mes_nombre]
            fecha_dd_mm_aaaa = f"{dia.zfill(2)}/{mes}/2025"
            fecha_leccionario = f"{int(dia)} de {mes_nombre}"
            return (fecha_dd_mm_aaaa, fecha_leccionario)
        
        # Buscar patrón "DD/MM/YYYY"
        match = re.search(patterns[1], query)
        if match:
            dia, mes, año = match.groups()
            fecha_dd_mm_aaaa = f"{dia.zfill(2)}/{mes.zfill(2)}/{año}"
            mes_nombre = meses_nombres.get(mes.zfill(2), 'enero')
            fecha_leccionario = f"{int(dia)} de {mes_nombre}"
            return (fecha_dd_mm_aaaa, fecha_leccionario)
        
        # Buscar patrón "DD-MM-YYYY"
        match = re.search(patterns[2], query)
        if match:
            dia, mes, año = match.groups()
            fecha_dd_mm_aaaa = f"{dia.zfill(2)}/{mes.zfill(2)}/{año}"
            mes_nombre = meses_nombres.get(mes.zfill(2), 'enero')
            fecha_leccionario = f"{int(dia)} de {mes_nombre}"
            return (fecha_dd_mm_aaaa, fecha_leccionario)
        
        # Buscar patrón "YYYY-MM-DD"
        match = re.search(patterns[3], query)
        if match:
            year, month, day = match.groups()
            fecha_dd_mm_aaaa = f"{day.zfill(2)}/{month.zfill(2)}/{year}"
            mes_nombre = meses_nombres.get(month.zfill(2), 'enero')
            fecha_leccionario = f"{int(day)} de {mes_nombre}"
            return (fecha_dd_mm_aaaa, fecha_leccionario)
        
        return (None, None)
    
    def _search_date_in_leccionario(self, contenido: str, fecha_dd_mm_aaaa: str) -> str:
        """
        Busca una fecha específica en el contenido del leccionario y devuelve la información de esa fila.
        Busca por formato dd/mm/aaaa en el documento Word.
        """
        try:
            # Dividir el contenido en líneas
            lineas = contenido.split('\n')
            
            # Buscar la fecha en formato dd/mm/aaaa en las líneas
            for i, linea in enumerate(lineas):
                if fecha_dd_mm_aaaa in linea:
                    # Encontrar el contenido de la fila completa
                    contenido_lectura = []
                    
                    # Agregar la línea actual
                    contenido_lectura.append(linea.strip())
                    
                    # Buscar las siguientes líneas que contengan información de la lectura
                    j = i + 1
                    while j < len(lineas) and j < i + 15:  # Máximo 15 líneas hacia adelante
                        siguiente_linea = lineas[j].strip()
                        if siguiente_linea:
                            # Verificar si es una nueva fecha (formato dd/mm/aaaa)
                            import re
                            if re.search(r'\d{1,2}/\d{1,2}/\d{4}', siguiente_linea):
                                break  # Nueva fecha encontrada, parar
                            contenido_lectura.append(siguiente_linea)
                        j += 1
                    
                    return '\n'.join(contenido_lectura)
            
            return None
            
        except Exception as e:
            logger.error(f"Error buscando fecha en leccionario: {e}")
            return None

    def get_conversation_history(self, conversation_id: str) -> List[Dict]:
        file_path = f"data/conversations/{conversation_id}.json"
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data.get("history", [])
                    elif isinstance(data, list):
                        return data
            except Exception as e:
                logger.error(f"Error cargando historial: {e}")
        return []

    def get_stats(self) -> Dict:
        return {
            "total_documents": self.vector_store.get_total_documents(),
            "document_titles": self.vector_store.get_document_titles(),
            "conversations": len(self.get_conversations()),
            "embedding_model": "BAAI/bge-large-en-v1.5",
            "reranker_available": self.reranker is not None
        }

class OpenRouterLLMService:
    """
    Cliente para interactuar con la API de OpenRouter.
    Permite el uso de una gran variedad de LLMs, incluyendo modelos gratuitos,
    a través de una única interfaz API.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "meta-llama/llama-3.1-405b-instruct"):
        """
        Inicializa el cliente de OpenRouter.

        Args:
            api_key (Optional[str]): La clave de API de OpenRouter. Si no se provee,
                                     se buscará en las variables de entorno.
            model (str): El identificador del modelo a utilizar en OpenRouter.
        """
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.model = model
        self.base_url = "https://openrouter.ai/api/v1"
        
        if not self.api_key:
            logger.warning("No se encontró la OPENROUTER_API_KEY. El acceso a algunos modelos podría estar restringido.")
        
        logger.info(f"Servicio OpenRouter LLM inicializado con el modelo: {model}")
    
    def generate_response(self, prompt: str, max_tokens: int = 4000) -> str:
        """Genera respuesta usando OpenRouter"""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://rag-teologia-catolica.com",
                "X-Title": "RAG Teología Católica"
            }
            
            data = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "Eres un asistente experto en teología católica. Proporciona respuestas detalladas, precisas y bien estructuradas basadas en los documentos proporcionados."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "top_p": 0.9
            }
            
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                logger.error(f"Error en OpenRouter: {response.status_code} - {response.text}")
                return self._fallback_response(prompt)
                
        except Exception as e:
            logger.error(f"Error generando respuesta con OpenRouter: {e}")
            return self._fallback_response(prompt)
    
    def _fallback_response(self, prompt: str) -> str:
        """Respuesta de fallback cuando OpenRouter falla"""
        return f"""Basándome en la información disponible, aquí tienes una respuesta estructurada:

**Análisis de la consulta:**
{prompt}

**Información relevante encontrada:**
- Los documentos contienen información valiosa sobre teología católica
- Se recomienda consultar directamente el Catecismo de la Iglesia Católica
- Para información más específica, reformula tu pregunta con términos más precisos

**Sugerencias:**
1. Usa términos específicos del Catecismo
2. Busca por sacramentos, doctrinas o temas particulares
3. Consulta con un sacerdote o catequista para información detallada

¿Te gustaría que busque información sobre algún tema específico?"""

# Clase principal para compatibilidad
class LanguageModel:
    """
    Clase de fachada principal que actúa como punto de entrada para la interfaz de usuario.
    
    Esta clase inicializa y mantiene referencias a todos los servicios de bajo nivel
    (RAG, LLM, embeddings, etc.), proporcionando una API simplificada para que la UI
    la consuma.
    """
    
    def __init__(self, backend="openrouter", model_name="meta-llama/llama-3.1-405b-instruct", embedding_model="BAAI/bge-large-en-v1.5", api_key=None):
        """
        Inicializa el modelo de lenguaje principal y todos sus componentes.

        Args:
            backend (str): El backend de LLM a utilizar.
            model_name (str): El modelo de LLM específico.
            embedding_model (str): El modelo de embedding a utilizar.
            api_key (Optional[str]): La clave de API (si es necesaria).
        """
        self.backend = backend
        self.model_name = model_name
        
        # Inicialización de todos los servicios principales
        self.embedding_service = AdvancedEmbeddingService(embedding_model)
        self.vector_store = AdvancedVectorStore(self.embedding_service.dimension)
        self.rag_service = AdvancedRAGService()
        self.llm_service = AdvancedLLMService(backend, model_name)
        
        # Sincroniza la base de datos SQLite con el almacén vectorial al iniciar
        self._sync_existing_documents()
        
        logger.info(f"LanguageModel principal inicializado con backend: {backend}")
    
    def _sync_existing_documents(self):
        """Sincroniza documentos existentes de la base de datos SQLite con el vector store"""
        try:
            import sqlite3
            db_path = "rag_docs.db"
            if not os.path.exists(db_path):
                logger.info("No se encontró base de datos SQLite existente")
                return
            
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT id, nombre, contenido, tipo, fecha, tema FROM documentos")
            rows = cursor.fetchall()
            conn.close()
            
            if not rows:
                logger.info("No hay documentos en la base de datos SQLite")
                return
            
            logger.info(f"Encontrados {len(rows)} documentos en la base de datos SQLite")
            
            # Verificar documentos ya procesados
            existing_titles = set(self.vector_store.get_document_titles())
            
            for row in rows:
                doc_id, nombre, contenido, tipo, fecha, tema = row
                
                if nombre in existing_titles:
                    logger.info(f"Documento '{nombre}' ya está en el vector store")
                    continue
                
                logger.info(f"Procesando documento existente: {nombre}")
                
                metadata = {
                    'document_id': str(doc_id),
                    'document_title': nombre,
                    'tipo': tipo,
                    'fecha': fecha,
                    'tema': tema,
                    'source': 'sqlite_sync'
                }
                
                chunks = self.rag_service.document_processor.chunk_text(contenido, metadata)
                if chunks:
                    chunk_texts = [chunk.content for chunk in chunks]
                    embeddings = self.embedding_service.encode_text(chunk_texts)
                    self.vector_store.add_documents(chunks, embeddings)
                    logger.info(f"Documento '{nombre}' sincronizado correctamente ({len(chunks)} chunks)")
                else:
                    logger.warning(f"No se pudieron generar chunks para '{nombre}'")
            
            logger.info("Sincronización de documentos completada")
            
        except Exception as e:
            logger.error(f"Error sincronizando documentos: {e}")
    
    def generate_answer(self, question: str, context: str = "", split_size: int = 1000, top_k: int = 5):
        """Genera respuesta usando el servicio RAG avanzado"""
        try:
            # Crear mensaje de chat
            message = ChatMessage(message=question)
            
            # Usar el servicio RAG para generar respuesta
            response = self.rag_service.chat(message)
            
            return response.response
            
        except Exception as e:
            logger.error(f"Error generando respuesta: {e}")
            return "Lo siento, hubo un error procesando tu pregunta. ¿Podrías reformularla?"
    
    def add_to_vector_store(self, text: str, metadata=None):
        """Agrega texto al vector store"""
        return self.rag_service.add_document(text, metadata)
    
    def search_vector_store(self, query: str, top_k: int = 5, use_hybrid=True):
        """Busca en el vector store"""
        try:
            # Generar embedding de la consulta
            query_embedding = self.embedding_service.encode_text(query)
            
            # Buscar en el vector store
            results = self.vector_store.search(query_embedding, k=top_k)
            
            # Convertir a formato de respuesta
            formatted_results = []
            for chunk, score in results:
                formatted_results.append({
                    'text': chunk.content,
                    'score': float(score),
                    'document_title': chunk.document_title,
                    'metadata': chunk.metadata
                })
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error en búsqueda: {e}")
            return []
    
    def process_document(self, file_content, file_name, metadata=None):
        """Procesa un documento y lo agrega al vector store"""
        try:
            # Extraer texto según el tipo de archivo
            text = self._extract_text_from_file(file_content, file_name)
            
            # Verificar que el texto no esté vacío
            if not text or len(text.strip()) < 10:
                logger.warning(f"El documento {file_name} está vacío o es muy corto")
                return text or "Documento vacío"
            
            # Crear metadata si no existe
            if metadata is None:
                metadata = {'document_title': file_name}
            else:
                metadata['document_title'] = file_name
            
            # Agregar al vector store
            success = self.add_to_vector_store(text, metadata)
            
            if success:
                return text
            else:
                raise Exception("Error agregando al vector store")
            
        except Exception as e:
            logger.error(f"Error procesando documento {file_name}: {e}")
            raise
    
    def _extract_text_from_file(self, file_content, file_name):
        """Extrae texto de diferentes tipos de archivos"""
        try:
            file_extension = file_name.lower().split('.')[-1]
            
            if file_extension == 'txt':
                # Archivo de texto plano
                if isinstance(file_content, bytes):
                    return file_content.decode('utf-8', errors='ignore')
                return str(file_content)
            
            elif file_extension == 'pdf':
                # Archivo PDF - requiere PyPDF2 o similar
                try:
                    import PyPDF2
                    import io
                    
                    if isinstance(file_content, bytes):
                        pdf_file = io.BytesIO(file_content)
                    else:
                        pdf_file = io.StringIO(str(file_content))
                    
                    pdf_reader = PyPDF2.PdfReader(pdf_file)
                    text = ""
                    for page in pdf_reader.pages:
                        text += page.extract_text() + "\n"
                    return text
                except ImportError:
                    logger.warning("PyPDF2 no disponible, tratando PDF como texto")
                    return str(file_content)
                except Exception as e:
                    logger.error(f"Error procesando PDF: {e}")
                    return str(file_content)
            
            elif file_extension in ['doc', 'docx']:
                # Archivo Word - requiere python-docx
                try:
                    import docx
                    import io
                    
                    if isinstance(file_content, bytes):
                        doc_file = io.BytesIO(file_content)
                    else:
                        # Si no es bytes, intentar convertir
                        doc_file = io.BytesIO(str(file_content).encode())
                    
                    doc = docx.Document(doc_file)
                    text = ""
                    for paragraph in doc.paragraphs:
                        text += paragraph.text + "\n"
                    
                    # También extraer texto de tablas
                    for table in doc.tables:
                        for row in table.rows:
                            for cell in row.cells:
                                text += cell.text + "\t"
                            text += "\n"
                    
                    return text
                except ImportError:
                    logger.warning("python-docx no disponible, tratando DOCX como texto")
                    if isinstance(file_content, bytes):
                        return file_content.decode('utf-8', errors='ignore')
                    return str(file_content)
                except Exception as e:
                    logger.error(f"Error procesando DOCX: {e}")
                    if isinstance(file_content, bytes):
                        return file_content.decode('utf-8', errors='ignore')
                    return str(file_content)
            
            else:
                # Tipo de archivo no reconocido, tratar como texto
                if isinstance(file_content, bytes):
                    return file_content.decode('utf-8', errors='ignore')
                return str(file_content)
                
        except Exception as e:
            logger.error(f"Error extrayendo texto de {file_name}: {e}")
            # Fallback: intentar decodificar como texto
            if isinstance(file_content, bytes):
                return file_content.decode('utf-8', errors='ignore')
            return str(file_content)
    
    def get_conversations(self):
        """Obtiene lista de conversaciones"""
        return self.rag_service.get_conversations()
    
    def get_conversation_history(self, conversation_id: str):
        """Obtiene historial de una conversación"""
        return self.rag_service.get_conversation_history(conversation_id)
    
    def get_stats(self):
        """Obtiene estadísticas del sistema"""
        return {
            'total_documents': self.vector_store.get_total_documents(),
            'document_titles': self.vector_store.get_document_titles(),
            'backend': self.backend,
            'model_name': self.model_name,
            'conversations': len(self.rag_service.get_conversations()),
            'embedding_model': 'BAAI/bge-large-en-v1.5',
            'reranker_available': self.rag_service.reranker is not None
        } 