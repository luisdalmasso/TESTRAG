import openai
import os
import numpy as np
import faiss
import logging
import random
import re
import json
import uuid
from typing import List, Dict, Optional, Tuple, Union
from dotenv import load_dotenv
import string
from sentence_transformers import SentenceTransformer, CrossEncoder
from pydantic import BaseModel
from datetime import datetime

# Cargar variables de entorno desde .env
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("llm")
fh = logging.FileHandler('server.log')
fh.setLevel(logging.DEBUG)
logger.addHandler(fh)

# Modelos de datos mejorados
class DocumentChunk(BaseModel):
    id: str
    document_id: str
    document_title: str
    content: str
    chunk_index: int
    embedding: Optional[List[float]] = None
    metadata: Optional[Dict] = None

class ChatMessage(BaseModel):
    message: str
    conversation_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    sources: List[str]
    conversation_id: str
    context_used: Optional[str] = None

class ConversationHistory(BaseModel):
    conversation_id: str
    title: str
    history: List[Dict]
    created_at: datetime = datetime.now()
    updated_at: datetime = datetime.now()

class AdvancedEmbeddingService:
    """Servicio de embeddings mejorado basado en el proyecto anterior"""
    
    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5"):
        try:
            # Configurar para evitar problemas con tensores meta
            import torch
            device = torch.device("cpu")
            
            self.model = SentenceTransformer(model_name, device=device)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Embedding service inicializado: {model_name}")
        except Exception as e:
            logger.error(f"Error inicializando embedding service: {e}")
            # Fallback a un modelo más simple
            try:
                self.model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
                self.dimension = self.model.get_sentence_embedding_dimension()
                logger.info("Usando modelo fallback: all-MiniLM-L6-v2")
            except Exception as e2:
                logger.error(f"Error con modelo fallback: {e2}")
                self.model = None
                self.dimension = 384  # Dimensión por defecto
        logger.info(f"Embedding service inicializado con modelo: {model_name}")
        
    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """Convierte texto a embeddings vectoriales"""
        if isinstance(text, str):
            text = [text]
        
        try:
            embeddings = self.model.encode(text, convert_to_tensor=False, normalize_embeddings=True)
            return embeddings
        except Exception as e:
            logger.error(f"Error encoding text: {e}")
            # Fallback a embeddings de ceros
            return np.zeros((len(text), self.dimension))
    
    def encode_documents(self, documents: List[str]) -> np.ndarray:
        """Procesa múltiples documentos para crear embeddings"""
        return self.encode_text(documents)
    
    def get_similarity(self, query_embedding: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
        """Calcula la similitud coseno entre query y documentos"""
        try:
            # Los embeddings ya están normalizados
            similarities = np.dot(doc_embeddings, query_embedding.T)
            return similarities.flatten()
        except Exception as e:
            logger.error(f"Error calculating similarity: {e}")
            return np.zeros(len(doc_embeddings))

class AdvancedVectorStore:
    """Vector store mejorado con FAISS y persistencia"""
    
    def __init__(self, dimension: int = 1024):
        self.index = None
        self.documents: List[DocumentChunk] = []
        self.dimension = dimension
        self.index_path = "data/vector_db/faiss_index.idx"
        self.docs_path = "data/vector_db/documents.json"
        
        # Crear directorio si no existe
        os.makedirs("data/vector_db", exist_ok=True)
        
        # Inicializar o cargar índice
        self._initialize_index()
    
    def _initialize_index(self):
        """Inicializa el índice FAISS"""
        if os.path.exists(self.index_path) and os.path.exists(self.docs_path):
            self.load_index()
        else:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.documents = []
    
    def add_documents(self, documents: List[DocumentChunk], embeddings: np.ndarray):
        """Añade documentos al índice vectorial"""
        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dimension)
        
        # Normalizar embeddings para producto interno
        faiss.normalize_L2(embeddings)
        
        # Añadir al índice
        self.index.add(embeddings.astype(np.float32))
        
        # Guardar documentos
        self.documents.extend(documents)
        
        # Guardar índice
        self.save_index()
        logger.info(f"Añadidos {len(documents)} documentos al vector store")
    
    def search(self, query_embedding: np.ndarray, k: int = 10) -> List[Tuple[DocumentChunk, float]]:
        """Busca documentos similares"""
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # Normalizar query
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query_embedding)
        
        # Buscar
        try:
            scores, indices = self.index.search(query_embedding, k)
        except Exception as e:
            logger.error(f"Error en búsqueda FAISS: {e}")
            return []
        
        # Convertir resultados
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents):
                results.append((self.documents[idx], float(score)))
        
        return results
    
    def save_index(self):
        """Guarda el índice y documentos"""
        if self.index is not None:
            faiss.write_index(self.index, self.index_path)
        
        # Guardar documentos como JSON
        docs_data = [doc.model_dump() for doc in self.documents]
        with open(self.docs_path, 'w', encoding='utf-8') as f:
            json.dump(docs_data, f, ensure_ascii=False, indent=2)
    
    def load_index(self):
        """Carga el índice y documentos"""
        try:
            if os.path.exists(self.index_path):
                self.index = faiss.read_index(self.index_path)
            
            if os.path.exists(self.docs_path):
                with open(self.docs_path, 'r', encoding='utf-8') as f:
                    docs_data = json.load(f)
                    self.documents = [DocumentChunk(**doc) for doc in docs_data]
                    
            logger.info(f"Vector store cargado con {len(self.documents)} documentos")
        except Exception as e:
            logger.error(f"Error al cargar índice: {e}")
            self.index = faiss.IndexFlatIP(self.dimension)
            self.documents = []
    
    def get_total_documents(self) -> int:
        """Retorna el número total de documentos"""
        return len(self.documents)
        
    def get_document_titles(self) -> List[str]:
        """Retorna una lista de títulos de documentos únicos"""
        if not self.documents:
            return []
        return list(set(doc.document_title for doc in self.documents))

class AdvancedDocumentProcessor:
    """Procesador de documentos mejorado con chunking inteligente"""
    
    def __init__(self, chunk_size: int = 2000, chunk_overlap: int = 400):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
    def chunk_text(self, text: str, metadata: Optional[Dict] = None) -> List[DocumentChunk]:
        """Divide el texto en chunks semánticos basados en oraciones"""
        import nltk
        from nltk.tokenize import sent_tokenize
        
        # Descargar tokenizador si no está presente
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        # Dividir en oraciones
        sentences = sent_tokenize(text)
        
        chunks = []
        current_chunk_text = ""
        chunk_index = 0
        
        # Agrupar oraciones en chunks
        for sentence in sentences:
            # Si añadir la nueva oración excede el tamaño del chunk, guardar el chunk actual
            if len(current_chunk_text) + len(sentence) > self.chunk_size:
                if current_chunk_text.strip():
                    chunks.append(DocumentChunk(
                        id=f"{metadata.get('document_id', str(uuid.uuid4()))}_{chunk_index}",
                        content=current_chunk_text.strip(),
                        document_id=metadata.get('document_id', str(uuid.uuid4())),
                        document_title=metadata.get('document_title', 'Unknown'),
                        chunk_index=chunk_index,
                        metadata=metadata
                    ))
                    chunk_index += 1
                    
                    # Implementar superposición (overlap)
                    overlap_sentences = sent_tokenize(current_chunk_text)[-3:]
                    current_chunk_text = " ".join(overlap_sentences)
                else:
                    current_chunk_text = ""

            current_chunk_text += " " + sentence
            
        # Añadir el último chunk si queda texto
        if current_chunk_text.strip():
            chunks.append(DocumentChunk(
                id=f"{metadata.get('document_id', str(uuid.uuid4()))}_{chunk_index}",
                content=current_chunk_text.strip(),
                document_id=metadata.get('document_id', str(uuid.uuid4())),
                document_title=metadata.get('document_title', 'Unknown'),
                chunk_index=chunk_index,
                metadata=metadata
            ))
            
        return chunks

class AdvancedLLMService:
    """Servicio LLM mejorado con mejor manejo de contexto y conversaciones"""
    
    def __init__(self, backend: str = "local", model_name: str = "gpt-4o-mini"):
        self.backend = backend
        self.model_name = model_name
        
        if backend == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                logger.warning("No se encontró OPENAI_API_KEY, usando backend local")
                self.backend = "local"
            else:
                self.client = openai.OpenAI(api_key=api_key)
        
        # Base de conocimientos local mejorada
        self.knowledge_base = {
            "eucaristía": {
                "definición": "La Eucaristía es el sacramento en el cual Jesucristo se hace presente bajo las especies de pan y vino.",
                "significado": "Es el memorial de la pasión, muerte y resurrección de Cristo.",
                "transustanciación": "El pan y el vino se convierten realmente en el Cuerpo y la Sangre de Cristo.",
                "frecuencia": "Los católicos deben recibir la Eucaristía al menos una vez al año."
            },
            "bautismo": {
                "definición": "El Bautismo es el primer sacramento de la iniciación cristiana.",
                "efectos": "Nos libera del pecado original y nos hace renacer como hijos de Dios.",
                "incorporación": "Nos incorpora a la Iglesia y nos hace partícipes de la misión de Cristo.",
                "necesidad": "Es necesario para la salvación."
            },
            "sacramentos": {
                "lista": "Los siete sacramentos son: Bautismo, Confirmación, Eucaristía, Penitencia, Unción de los Enfermos, Orden Sacerdotal y Matrimonio.",
                "iniciación": "Bautismo, Confirmación, Eucaristía",
                "curación": "Penitencia, Unción de los Enfermos",
                "servicio": "Orden Sacerdotal, Matrimonio"
            },
            "trinidad": {
                "definición": "La Santísima Trinidad es el misterio de un solo Dios en tres Personas: Padre, Hijo y Espíritu Santo.",
                "padre": "Dios Padre, creador del cielo y de la tierra.",
                "hijo": "Dios Hijo, Jesucristo, encarnado por obra del Espíritu Santo.",
                "espíritu santo": "Dios Espíritu Santo, que procede del Padre y del Hijo."
            },
            "maría": {
                "definición": "María es la Madre de Dios y de la Iglesia.",
                "títulos": "Virgen, Inmaculada, Asunta al cielo, Madre de la Iglesia.",
                "inmaculada concepción": "María fue concebida sin pecado original.",
                "asunción": "María fue llevada al cielo en cuerpo y alma.",
                "intercesión": "María intercede por nosotros ante su Hijo."
            },
            "papa": {
                "definición": "El Papa es el sucesor de San Pedro y el Vicario de Cristo en la tierra.",
                "autoridad": "Tiene autoridad suprema sobre toda la Iglesia.",
                "infalibilidad": "El Papa es infalible cuando define ex cathedra en materia de fe y moral."
            },
            "iglesia": {
                "definición": "La Iglesia es el Cuerpo Místico de Cristo.",
                "características": "Una, Santa, Católica y Apostólica.",
                "misión": "Evangelizar y administrar los sacramentos."
            },
            "oración": {
                "definición": "La oración es la elevación del alma a Dios.",
                "tipos": "Oración de adoración, de acción de gracias, de petición y de intercesión.",
                "importancia": "Es fundamental para la vida espiritual."
            },
            "confesión": {
                "definición": "La Confesión es el sacramento de la Penitencia.",
                "pasos": "Examen de conciencia, contrición, propósito de enmienda, confesión y satisfacción.",
                "frecuencia": "Se debe confesar al menos una vez al año."
            },
            "misa": {
                "definición": "La Misa es la celebración de la Eucaristía.",
                "partes": "Liturgia de la Palabra y Liturgia Eucarística.",
                "obligación": "Los católicos deben asistir a Misa los domingos y fiestas de guardar."
            },
            "pecado": {
                "definición": "El pecado es una ofensa a Dios.",
                "tipos": "Pecado mortal y pecado venial.",
                "consecuencias": "El pecado mortal rompe la amistad con Dios."
            },
            "gracia": {
                "definición": "La gracia es el don gratuito de Dios.",
                "tipos": "Gracia santificante y gracia actual.",
                "medios": "Los sacramentos son los principales medios de gracia."
            }
        }
    
    def generate_response(self, query: str, context_chunks: List[DocumentChunk], conversation_history: Optional[List[Dict]] = None) -> str:
        """Genera una respuesta usando el contexto recuperado y el historial de conversación"""
        
        if conversation_history is None:
            conversation_history = []
            
        # Construir contexto
        context = self._build_context(context_chunks)
        
        # Construir prompt
        system_prompt = self._get_system_prompt()
        user_prompt = self._build_user_prompt(query, context)
        
        # Construir la lista de mensajes para el LLM
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(conversation_history)
        messages.append({"role": "user", "content": user_prompt})
        
        try:
            if self.backend == "openai":
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=1500
                )
                return response.choices[0].message.content
            else:
                # Fallback a respuesta local mejorada
                return self._local_response(query, context, conversation_history)
        
        except Exception as e:
            logger.error(f"Error al generar respuesta: {e}")
            return self._fallback_response(query, context)
    
    def _build_context(self, chunks: List[DocumentChunk]) -> str:
        """Construye el contexto a partir de los chunks recuperados"""
        context_parts = []
        for chunk in chunks:
            context_parts.append(f"Fuente: {chunk.document_title}\n{chunk.content}")
        
        return "\n\n---\n\n".join(context_parts)
    
    def _get_system_prompt(self) -> str:
        """Retorna el prompt del sistema"""
        return """
Eres un asistente especializado en teología cristiana católica. Tu función es responder preguntas sobre doctrina, historia de la iglesia, sacramentos, Biblia y temas relacionados con la fe cristiana.

Instrucciones:
1. Basa tus respuestas en la información proporcionada en el contexto
2. Si no tienes información suficiente, indícalo claramente
3. Mantén un tono respetuoso y académico
4. Cita las fuentes cuando sea apropiado
5. Si la pregunta no está relacionada con teología, redirige amablemente al tema
6. Proporciona respuestas precisas y bien fundamentadas
7. Puedes usar Markdown para formatear tus respuestas (negritas, cursivas, listas, etc.) y emojis para dar un toque más amigable
8. Cuando te pregunten sobre lecturas del leccionario para el año 2025 buscalas en el documento "LECCIONARIO-2025.pdf"

Recuerda que estás ayudando a personas que buscan comprender mejor la fe cristiana.
        """
    
    def _build_user_prompt(self, query: str, context: str) -> str:
        """Construye el prompt del usuario"""
        return f"""
Contexto de referencia:
{context}

Pregunta del usuario: {query}

Por favor, responde la pregunta basándote en el contexto proporcionado. Si el contexto no contiene información suficiente, indícalo y proporciona una respuesta general si es posible.
        """
    
    def _local_response(self, query: str, context: str, conversation_history: List[Dict]) -> str:
        """Respuesta local mejorada con base de conocimientos"""
        query_lower = query.lower()
        
        # Buscar en la base de conocimientos
        for keyword, knowledge in self.knowledge_base.items():
            if keyword in query_lower:
                response_parts = []
                response_parts.append(f"**{keyword.title()}:** {knowledge.get('definición', knowledge.get('lista', ''))}")
                
                # Agregar información adicional
                for key, value in knowledge.items():
                    if key != 'definición' and key != 'lista':
                        response_parts.append(f"**{key.title()}:** {value}")
                
                # Agregar contexto si está disponible
                if context:
                    response_parts.append(f"\n\n**Información adicional de los documentos:**\n{context[:500]}...")
                
                return "\n\n".join(response_parts)
        
        # Si no hay respuesta predefinida, usar contexto
        if context:
            return f"Basándome en la información disponible en los documentos:\n\n{context[:800]}...\n\nPara obtener información más específica, te recomiendo consultar el Catecismo de la Iglesia Católica o cargar documentos adicionales."
        
        # Respuesta genérica
        return "No tengo información específica sobre esa pregunta en mi base de conocimientos. Te sugiero:\n\n1. Consultar el Catecismo de la Iglesia Católica\n2. Hablar con un sacerdote o catequista\n3. Cargar documentos relacionados con tu pregunta en la aplicación"
    
    def _fallback_response(self, query: str, context: str) -> str:
        """Respuesta de respaldo cuando no hay acceso a LLM"""
        return f"""
Basándome en la información disponible en nuestra base de conocimiento sobre teología:

{context[:500]}...

Para obtener una respuesta más detallada y personalizada, por favor configura tu API key de OpenAI en el archivo .env.

Si tienes preguntas específicas sobre: {query}, te recomiendo consultar fuentes teológicas autorizadas o contactar con un teólogo calificado.
        """

class AdvancedRAGService:
    """Servicio RAG mejorado con re-ranking y persistencia de conversaciones"""
    
    def __init__(self):
        self.embedding_service = AdvancedEmbeddingService()
        self.vector_store = AdvancedVectorStore(dimension=self.embedding_service.dimension)
        self.document_processor = AdvancedDocumentProcessor()
        self.llm_service = AdvancedLLMService()
        
        # Inicializar re-ranker
        try:
            import torch
            device = torch.device("cpu")
            self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device=device)
            logger.info("Re-ranker inicializado correctamente")
        except Exception as e:
            logger.warning(f"No se pudo inicializar re-ranker: {e}")
            try:
                # Intentar con un modelo más simple
                self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-2-v2', device='cpu')
                logger.info("Re-ranker fallback inicializado")
            except Exception as e2:
                logger.warning(f"No se pudo inicializar re-ranker fallback: {e2}")
                self.reranker = None
        
        # Crear directorio de conversaciones si no existe
        os.makedirs("data/conversations", exist_ok=True)
    
    def _save_conversation(self, conversation_id: str, history: List[Dict]):
        """Guarda el historial de una conversación en un archivo JSON"""
        file_path = f"data/conversations/{conversation_id}.json"
        
        # El título será el primer mensaje del usuario
        title = history[0]['content'] if history and history[0]['role'] == 'user' else 'Nueva Conversación'
        
        data_to_save = {
            "title": title,
            "history": history,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat()
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, ensure_ascii=False, indent=4)

    def _load_conversation(self, conversation_id: str) -> List[Dict]:
        """Carga el historial de una conversación desde un archivo JSON"""
        file_path = f"data/conversations/{conversation_id}.json"
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data.get("history", [])
                elif isinstance(data, list):
                    return data
        return []
    
    def chat(self, message: ChatMessage) -> ChatResponse:
        """Procesa un mensaje de chat y genera respuesta"""
        
        # Generar embedding de la consulta
        query_embedding = self.embedding_service.encode_text(message.message)
        
        # Buscar documentos relevantes
        results = self.vector_store.search(query_embedding, k=10)  # Obtener más resultados para el re-ranking
        
        # Extraer chunks y fuentes
        retrieved_chunks = [result[0] for result in results]
        
        # Re-ranking de los resultados si está disponible
        if retrieved_chunks and self.reranker:
            try:
                pairs = [[message.message, chunk.content] for chunk in retrieved_chunks]
                scores = self.reranker.predict(pairs)
                
                # Combinar chunks y scores y ordenar
                reranked_results = sorted(zip(retrieved_chunks, scores), key=lambda x: x[1], reverse=True)
                
                # Seleccionar los mejores chunks después del re-ranking
                context_chunks = [result[0] for result in reranked_results[:5]]
            except Exception as e:
                logger.warning(f"Error en re-ranking: {e}")
                context_chunks = retrieved_chunks[:5]
        else:
            context_chunks = retrieved_chunks[:5]

        sources = list(set([chunk.document_title for chunk in context_chunks]))
        
        # Obtener historial de conversación
        conversation_id = message.conversation_id or str(uuid.uuid4())
        conversation_history = self._load_conversation(conversation_id)
        
        # Generar respuesta
        response = self.llm_service.generate_response(
            message.message,
            context_chunks,
            conversation_history
        )
        
        # Actualizar historial
        updated_history = conversation_history + [
            {"role": "user", "content": message.message},
            {"role": "assistant", "content": response}
        ]
        self._save_conversation(conversation_id, updated_history)
        
        return ChatResponse(
            response=response,
            sources=sources,
            conversation_id=conversation_id,
            context_used="\n\n".join([chunk.content for chunk in context_chunks])
        )
    
    def add_document(self, text: str, metadata: Optional[Dict] = None) -> bool:
        """Procesa un documento y lo añade a la base de conocimiento"""
        try:
            # Crear metadata si no existe
            if metadata is None:
                metadata = {
                    'document_id': str(uuid.uuid4()),
                    'document_title': 'Documento sin título',
                    'uploaded_at': datetime.now().isoformat()
                }
            
            # Dividir en chunks
            chunks = self.document_processor.chunk_text(text, metadata)
            if not chunks:
                logger.warning("No se generaron chunks válidos")
                return False

            # Generar embeddings
            chunk_texts = [chunk.content for chunk in chunks]
            embeddings = self.embedding_service.encode_documents(chunk_texts)

            # Añadir al vector store
            self.vector_store.add_documents(chunks, embeddings)
            
            logger.info(f"Documento '{metadata.get('document_title', 'Unknown')}' procesado correctamente")
            return True
            
        except Exception as e:
            logger.error(f"Error procesando documento: {e}")
            return False

    def get_conversations(self) -> List[Dict]:
        """Obtiene la lista de conversaciones con sus IDs y títulos"""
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

    def get_conversation_history(self, conversation_id: str) -> List[Dict]:
        """Obtiene el historial de una conversación específica"""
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
                logger.error(f"Error cargando historial de conversación: {e}")
        return []

    def get_stats(self) -> Dict:
        """Retorna estadísticas del sistema"""
        return {
            "total_documents": self.vector_store.get_total_documents(),
            "document_titles": self.vector_store.get_document_titles(),
            "conversations": len(self.get_conversations()),
            "embedding_model": "BAAI/bge-large-en-v1.5",
            "reranker_available": self.reranker is not None
        }

# Clase principal para compatibilidad con el código existente
class LanguageModel:
    """Clase principal que integra todos los servicios avanzados"""
    
    def __init__(self, backend="local", model_name="gpt-4o-mini", embedding_model="BAAI/bge-large-en-v1.5", api_key=None):
        self.backend = backend
        self.rag_service = AdvancedRAGService()
        self.llm_service = AdvancedLLMService(backend=backend, model_name=model_name)
        self.embedding_service = AdvancedEmbeddingService(embedding_model)
        self.vector_store = AdvancedVectorStore(dimension=self.embedding_service.dimension)
        
        logger.info(f"LanguageModel inicializado con backend: {backend}")

    def generate_answer(self, question: str, context: str = "", split_size: int = 1000, top_k: int = 5):
        """Genera respuesta usando el servicio RAG avanzado"""
        try:
            # Crear mensaje de chat
            message = ChatMessage(message=question)
            
            # Procesar con RAG
            response = self.rag_service.chat(message)
            
            return response.response, response.sources
            
        except Exception as e:
            logger.error(f"Error generando respuesta: {e}")
            return f"Error al generar respuesta: {str(e)}", []

    def add_to_vector_store(self, text: str, metadata=None):
        """Agrega texto al vector store usando el servicio RAG"""
        try:
            return self.rag_service.add_document(text, metadata)
        except Exception as e:
            logger.error(f"Error agregando al vector store: {e}")
            return False

    def search_vector_store(self, query: str, top_k: int = 5, use_hybrid=True):
        """Busca en el vector store con re-ranking"""
        try:
            query_embedding = self.embedding_service.encode_text(query)
            results = self.vector_store.search(query_embedding, k=top_k)
            
            # Convertir a formato esperado
            search_results = []
            for chunk, score in results:
                search_results.append({
                    'text': chunk.content,
                    'score': score,
                    'method': 'vector',
                    'source': chunk.document_title
                })
            
            return search_results
        except Exception as e:
            logger.error(f"Error buscando en vector store: {e}")
            return []

    def process_document(self, file_content, file_name, metadata=None):
        """Procesa documento y lo agrega al vector store"""
        try:
            # Extraer texto del documento (simplificado)
            if isinstance(file_content, bytes):
                text = file_content.decode('utf-8', errors='ignore')
            else:
                text = str(file_content)
            
            # Crear metadata
            if metadata is None:
                metadata = {
                    'document_id': str(uuid.uuid4()),
                    'document_title': file_name,
                    'uploaded_at': datetime.now().isoformat()
                }
            
            # Agregar al vector store
            success = self.rag_service.add_document(text, metadata)
            
            if success:
                return text
            else:
                raise Exception("Error procesando documento")
                
        except Exception as e:
            logger.error(f"Error procesando documento {file_name}: {e}")
            raise

    def get_conversations(self):
        """Obtiene las conversaciones disponibles"""
        return self.rag_service.get_conversations()

    def get_conversation_history(self, conversation_id: str):
        """Obtiene el historial de una conversación"""
        return self.rag_service.get_conversation_history(conversation_id)

    def get_stats(self):
        """Obtiene estadísticas del sistema"""
        return self.rag_service.get_stats()