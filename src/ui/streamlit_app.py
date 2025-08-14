import streamlit as st
import sys
import os
import uuid

# Agregar el directorio src al PATH para que Python pueda encontrar los módulos
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Importar el nuevo modelo avanzado
try:
    from llm.model_advanced import LanguageModel
    st.success("✅ Modelo avanzado cargado correctamente")
except ImportError:
    # Fallback al modelo anterior si no está disponible
    from llm.model import LanguageModel
    st.warning("⚠️ Usando modelo anterior (modelo avanzado no disponible)")

from rag.retriever import LeccionarioRetriever

# --- Cache para el modelo de lenguaje ---
@st.cache_resource
def load_llm_model(backend, model_name=None):
    """Carga el modelo de lenguaje y lo cachea para evitar recargas."""
    try:
        if backend == "openai" and model_name:
            return LanguageModel(backend="openai", model_name=model_name)
        else:
            return LanguageModel(backend="openroute")
    except Exception as e:
        st.error(f"Error crítico al cargar el modelo: {e}")
        return None

def main_app():
    """
    Función principal que construye y ejecuta la interfaz de usuario de la aplicación
    de teología católica usando Streamlit.
    
    Esta función se encarga de:
    - Configurar la barra lateral para la selección del modelo y backend.
    - Inicializar los servicios de backend (LanguageModel, LeccionarioRetriever).
    - Renderizar la estructura de la aplicación con pestañas.
    - Manejar la lógica de interacción del usuario para cada pestaña.
    """
    try:
        # --- 1. CONFIGURACIÓN INICIAL Y BARRA LATERAL ---
        st.sidebar.header("🚀 Configuración Avanzada")
        
        # Selección del backend (local u OpenAI)
        backend_options = ["openroute", "openai"]
        backend = st.sidebar.selectbox("Backend", backend_options, index=0, help="Elige 'local' para usar el modelo gratuito o 'openai' para usar la API de OpenAI.")
        
        if backend == "openai":
            llm_model = st.sidebar.text_input("Modelo OpenAI", value="gpt-4o-mini")
            st.sidebar.info("🔧 Usando OpenAI (requiere API key en .env)")
        else:
            llm_model = "openroute" # El modelo openroute está preconfigurado
            st.sidebar.info("🔧 Usando modelo openroute avanzado (gratuito)")

        # Cargar el modelo usando la función cacheada
        language_model = load_llm_model(backend, llm_model)
        
        if language_model is None:
            st.error("El modelo de lenguaje no pudo ser cargado. La aplicación no puede continuar.")
            return

        st.sidebar.success(f"✅ Modelo '{backend}' cargado desde caché.")
        
        # Inicialización del gestor de documentos de la base de datos
        try:
            doc_retriever = LeccionarioRetriever()
        except Exception as e:
            st.error(f"Error inicializando retriever: {str(e)}")
            return # Detener la app si el retriever falla

        # --- 2. TÍTULO PRINCIPAL Y ESTADO DEL SISTEMA ---
        st.title("🤖 Teología Católica - Sistema RAG Avanzado")
        st.write("Bienvenido a la aplicación de preguntas y respuestas sobre teología católica con IA avanzada.")

        # Mostrar información del estado avanzado
        with st.expander("ℹ️ Información del Sistema Avanzado"):
            st.write(f"**Backend activo:** {language_model.backend}")
            if language_model.backend == "local":
                st.write("**Estado:** Funcionando con modelo local avanzado")
                st.write("**Características:** Base de conocimientos expandida + RAG avanzado")
                st.write("**Embeddings:** BAAI/bge-large-en-v1.5 (alta calidad)")
                st.write("**Re-ranking:** CrossEncoder para mejor relevancia")
                st.write("**Chunking:** Inteligente con overlap semántico")
            else:
                st.write("**Estado:** Funcionando con OpenAI")
            st.write("**Vector store:** FAISS optimizado")
            st.write("**Persistencia:** Conversaciones guardadas automáticamente")
            st.write("**Búsqueda:** Híbrida con re-ranking")

        # Obtener estadísticas del sistema
        try:
            stats = language_model.get_stats()
            st.sidebar.markdown("---")
            st.sidebar.subheader("📊 Estadísticas del Sistema")
            st.sidebar.write(f"📚 Documentos: {stats.get('total_documents', 0)}")
            st.sidebar.write(f"💬 Conversaciones: {stats.get('conversations', 0)}")
            st.sidebar.write(f"🔍 Re-ranker: {'✅' if stats.get('reranker_available', False) else '❌'}")
        except Exception as e:
            st.sidebar.warning(f"No se pudieron cargar estadísticas: {e}")

        # Tabs principales
        main_tabs = st.tabs(["💬 Chat Avanzado", "📖 Lectura del día", "📁 Cargar documento", "📋 Documentos cargados", "📊 Historial", "⚙️ Configuración"])

        # --- Tab de Chat Avanzado ---
        with main_tabs[0]:
            st.header("💬 Chat Avanzado de Teología Católica")
            
            # Gestión del estado de la sesión para mantener la persistencia durante la interacción del usuario
            if 'chat_history' not in st.session_state:
                st.session_state.chat_history = []
            if 'conversation_context' not in st.session_state:
                st.session_state.conversation_context = ""
            if 'conversation_id' not in st.session_state:
                st.session_state.conversation_id = str(uuid.uuid4())
            
            # Mostrar ejemplos de preguntas
            with st.expander("💡 Ejemplos de preguntas"):
                st.write("""
                **Temas principales disponibles:**
                - ¿Qué es la Eucaristía?
                - ¿Cuál es el significado del bautismo?
                - ¿Cuáles son los sacramentos de la Iglesia Católica?
                - ¿Qué es la Santísima Trinidad?
                - ¿Quién es María en la Iglesia?
                - ¿Qué es la oración?
                - ¿Qué es la confesión?
                - ¿Qué es el pecado?
                - ¿Qué es la gracia?
                - ¿Cuál es el papel del Papa?
                """)
            
            # Configuración de búsqueda avanzada
            with st.expander("🔍 Configuración de Búsqueda Avanzada"):
                col1, col2 = st.columns(2)
                with col1:
                    use_hybrid = st.checkbox("Búsqueda híbrida (Vector + Re-ranking)", value=True, 
                                           help="Combina búsqueda vectorial con re-ranking para mejor relevancia")
                    top_k = st.slider("Número de resultados", min_value=1, max_value=20, value=10,
                                     help="Cantidad de fragmentos relevantes a recuperar")
                with col2:
                    show_scores = st.checkbox("Mostrar scores de similitud", value=False,
                                            help="Muestra los puntajes de relevancia de cada resultado")
                    show_method = st.checkbox("Mostrar método de búsqueda", value=False,
                                            help="Indica si el resultado viene de búsqueda vectorial o re-ranking")
                    use_conversation_context = st.checkbox("Usar contexto de conversación", value=True,
                                                         help="Considera las preguntas anteriores para mejor contexto")
            
            # Filtros avanzados
            st.subheader("🎯 Filtros Avanzados de Búsqueda")
            col1, col2, col3 = st.columns(3)
            with col1:
                filtro_tipo = st.selectbox("Filtrar por tipo de documento", ["Todos", "usuario", "leccionario", "catecismo", "enciclica", "otro"], index=0)
            with col2:
                filtro_fecha = st.date_input("Filtrar por fecha de documento (opcional)", key="filtro_fecha")
            with col3:
                filtro_tema = st.text_input("Filtrar por tema o palabra clave (opcional)", key="filtro_tema")
            
            # Botones de control del chat
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                if st.button("🆕 Nuevo Chat", help="Iniciar una nueva conversación"):
                    st.session_state.chat_history = []
                    st.session_state.conversation_context = ""
                    st.session_state.conversation_id = str(uuid.uuid4())
                    st.rerun()
            with col2:
                if st.button("📥 Descargar Chat", help="Descargar el historial de la conversación"):
                    if st.session_state.chat_history:
                        chat_text = ""
                        for i, msg in enumerate(st.session_state.chat_history, 1):
                            chat_text += f"--- Mensaje {i} ---\n"
                            chat_text += f"Usuario: {msg['pregunta']}\n"
                            chat_text += f"Asistente: {msg['respuesta']}\n"
                            if msg.get('referencias'):
                                chat_text += f"Referencias: {msg['referencias']}\n"
                            chat_text += "\n"
                        
                        st.download_button(
                            label="📥 Descargar chat",
                            data=chat_text,
                            file_name=f"chat_teologia_avanzado_{st.session_state.get('chat_id', 'general')}.txt",
                            mime="text/plain"
                        )
            with col3:
                if st.button("🗑️ Limpiar Chat", help="Eliminar todo el historial"):
                    st.session_state.chat_history = []
                    st.session_state.conversation_context = ""
                    st.session_state.conversation_id = str(uuid.uuid4())
                    st.rerun()
            with col4:
                if st.button("📊 Ver Conversaciones", help="Ver todas las conversaciones guardadas"):
                    try:
                        conversations = language_model.get_conversations()
                        if conversations:
                            st.sidebar.subheader("💾 Conversaciones Guardadas")
                            for conv in conversations:
                                st.sidebar.write(f"📝 {conv['title'][:30]}...")
                        else:
                            st.sidebar.info("No hay conversaciones guardadas")
                    except Exception as e:
                        st.sidebar.error(f"Error cargando conversaciones: {e}")
            
            # Mostrar historial del chat
            if st.session_state.chat_history:
                st.subheader("📝 Historial de la Conversación")
                for i, msg in enumerate(st.session_state.chat_history):
                    with st.container():
                        # Mensaje del usuario
                        st.markdown(f"**👤 Usuario:** {msg['pregunta']}")
                        
                        # Respuesta del asistente
                        with st.expander(f"🤖 Respuesta {i+1}", expanded=True):
                            st.markdown(msg['respuesta'])
                            
                            # Mostrar referencias si están disponibles
                            if msg.get('referencias') and show_scores:
                                st.markdown("**📚 Referencias utilizadas:**")
                                for j, ref in enumerate(msg['referencias'], 1):
                                    st.code(f"Referencia {j}: {ref[:200]}...", language="markdown")
                        
                        st.divider()
            
            # Input para nueva pregunta
            st.subheader("💭 Haz tu pregunta")
            user_question = st.text_input("¿Cuál es tu pregunta sobre teología católica?", key="user_question_input")
            
            # Botón de envío
            send_btn = st.button("🚀 Enviar pregunta", key="send_btn", type="primary")
            
            # Lógica principal de procesamiento de preguntas del usuario
            if send_btn and user_question:
                try:
                    with st.spinner("🤔 Procesando tu pregunta con IA avanzada..."):
                        # --- A. PREPARACIÓN DEL CONTEXTO Y FILTROS ---
                        
                        # Recopilar filtros de la UI
                        tipo_val = filtro_tipo if filtro_tipo != "Todos" else None
                        fecha_val = filtro_fecha.strftime("%Y-%m-%d") if filtro_fecha else None
                        tema_val = filtro_tema if filtro_tema else None
                        
                        # Obtener todos los documentos desde la base de datos
                        documentos_disponibles = doc_retriever.obtener_documentos()
                        
                        # Aplicar filtros a los documentos recuperados
                        docs_filtrados = documentos_disponibles
                        if tipo_val:
                            docs_filtrados = [d for d in docs_filtrados if d.get('tipo') == tipo_val]
                        if tema_val:
                            docs_filtrados = [d for d in docs_filtrados if d.get('tema') and tema_val.lower() in d.get('tema', '').lower()]
                        if fecha_val:
                            docs_filtrados = [d for d in docs_filtrados if d.get('fecha') == fecha_val]
                        
                        # Construir el contexto a partir de los documentos filtrados
                        # (Nota: El modelo avanzado ya no requiere pasar el texto completo,
                        # pero este paso se mantiene por si se usa un modelo más simple)
                        contexto_documentos = ""
                        if docs_filtrados:
                            st.info(f"📚 Buscando en {len(docs_filtrados)} documentos cargados...")
                            for doc in docs_filtrados:
                                contexto_documentos += f"\n\n--- Documento: {doc.get('nombre', 'Sin nombre')} ---\n"
                                contexto_documentos += doc.get('contenido', '')
                        
                        # --- B. LLAMADA AL SERVICIO RAG ---
                        
                        # El modelo avanzado ('model_advanced.py') gestiona internamente el historial
                        # y el contexto de la conversación a través del conversation_id.
                        try:
                            from llm.model_advanced import ChatMessage
                            # Crear el objeto de mensaje que espera el backend
                            chat_message = ChatMessage(
                                message=user_question,
                                conversation_id=st.session_state.conversation_id
                            )
                            
                            # Llamada principal al método 'chat' del servicio RAG, que orquesta todo el proceso
                            response = language_model.rag_service.chat(chat_message)
                            
                            answer = response.response
                            references = response.sources
                            
                            # Mostrar información de búsqueda avanzada
                            if show_scores or show_method:
                                st.info("🔍 **Resultados de búsqueda avanzada:**")
                                st.write(f"📊 Documentos encontrados: {len(references)}")
                                st.write(f"🎯 Re-ranking aplicado: {'Sí' if language_model.rag_service.reranker else 'No'}")
                                for i, source in enumerate(references, 1):
                                    st.write(f"{i}. {source}")
                            
                        except Exception as e:
                            st.warning(f"⚠️ Error en búsqueda avanzada: {str(e)}")
                            # Fallback a búsqueda simple
                            search_results = language_model.search_vector_store(user_question, top_k=top_k, use_hybrid=use_hybrid)
                            if search_results:
                                answer = f"Basándome en la información disponible:\n\n{search_results[0]['text'][:500]}..."
                                references = [result.get('source', 'Unknown') for result in search_results]
                            else:
                                answer = "No encontré información específica sobre tu pregunta en los documentos cargados."
                                references = []
                        
                        # Verificar si la respuesta es válida
                        if answer.startswith("Error al generar respuesta"):
                            st.error(f"❌ {answer}")
                            return
                        elif not answer.strip() or answer.strip() == "Respuesta:":
                            st.warning("⚠️ No se pudo generar una respuesta útil.")
                            st.info("💡 Intenta con una pregunta más específica o carga algunos documentos primero.")
                            return
                        
                        # Agregar al historial del chat
                        st.session_state.chat_history.append({
                            "pregunta": user_question, 
                            "respuesta": answer, 
                            "referencias": references, 
                            "filtros": {"tipo": tipo_val, "fecha": fecha_val, "tema": tema_val},
                            "config_busqueda": {
                                "hybrid": use_hybrid,
                                "top_k": top_k,
                                "show_scores": show_scores,
                                "show_method": show_method,
                                "use_conversation_context": use_conversation_context
                            }
                        })
                        
                        # Actualizar contexto de conversación
                        st.session_state.conversation_context = f"Última pregunta: {user_question}\nÚltima respuesta: {answer[:300]}..."
                        
                        # Mostrar respuesta inmediata
                        st.success("✅ Respuesta generada con IA avanzada.")
                        st.markdown("**🤖 Respuesta:**")
                        st.markdown(answer)
                        
                        if references and show_scores:
                            st.markdown("**📚 Fuentes utilizadas:**")
                            for idx, ref in enumerate(references, 1):
                                st.code(f"Fuente {idx}: {ref}", language="markdown")
                        
                        # Mostrar información de documentos utilizados
                        if docs_filtrados:
                            st.info(f"📚 Respuesta basada en {len(docs_filtrados)} documentos cargados")
                            with st.expander("📋 Documentos utilizados"):
                                for doc in docs_filtrados:
                                    st.write(f"- **{doc.get('nombre', 'Sin nombre')}** ({doc.get('tipo', 'Sin tipo')})")
                        
                        # Limpiar el input
                        st.rerun()
                        
                except Exception as e:
                    st.error(f"❌ Error inesperado: {str(e)}")
                    st.info("💡 Intenta con una pregunta más simple o contacta al administrador.")
            elif send_btn and not user_question:
                st.toast("Por favor, ingresa una pregunta.", icon="⚠️")

        # --- Tab de Lectura del día ---
        with main_tabs[1]:
            st.header("📖 Lectura del día")
            if st.button("Mostrar lectura", key="reading_btn"):
                try:
                    with st.spinner("Recuperando lectura..."):
                        from datetime import datetime
                        today = datetime.now().strftime("%Y-%m-%d")
                        lecturas = doc_retriever.get_lectura_del_dia(today)
                        
                        if lecturas:
                            st.success("✅ Lectura del día recuperada correctamente.")
                            st.markdown("**📖 Lecturas del día:**")
                            for i, lectura in enumerate(lecturas, 1):
                                st.markdown(f"**{i}.** {lectura}")
                        else:
                            st.info("ℹ️ No hay lecturas disponibles para hoy.")
                            st.info("💡 Puedes cargar un leccionario en la pestaña 'Cargar documento'.")
                except Exception as e:
                    st.error(f"❌ Error recuperando lectura: {str(e)}")

        # --- Tab de Cargar documento ---
        with main_tabs[2]:
            st.header("📁 Cargar Documento")
            st.write("Sube documentos de hasta 50MB (.txt, .pdf, .doc, .docx) para expandir la base de conocimientos.")
            
            uploaded_file = st.file_uploader("Selecciona un archivo", type=['txt', 'pdf', 'doc', 'docx'], key="file_uploader")
            
            if uploaded_file is not None:
                # Mostrar información del archivo
                file_details = {
                    "Nombre": uploaded_file.name,
                    "Tipo": uploaded_file.type,
                    "Tamaño": f"{uploaded_file.size / 1024 / 1024:.2f} MB"
                }
                st.write("**📄 Información del archivo:**")
                for key, value in file_details.items():
                    st.write(f"- {key}: {value}")
                
                # Formulario para metadatos
                st.subheader("📝 Metadatos del documento")
                col1, col2 = st.columns(2)
                with col1:
                    doc_tipo = st.selectbox("Tipo de documento", ["usuario", "leccionario", "catecismo", "enciclica", "otro"], index=0)
                    doc_fecha = st.date_input("Fecha del documento", key="doc_fecha")
                with col2:
                    doc_tema = st.text_input("Tema o categoría", placeholder="Ej: Eucaristía, Bautismo, etc.")
                    doc_descripcion = st.text_area("Descripción (opcional)", placeholder="Breve descripción del contenido")
                
                # Botón para procesar
                if st.button("🔄 Procesar documento", key="process_btn"):
                    try:
                        with st.spinner("Procesando documento con sistema avanzado..."):
                            # Leer contenido del archivo
                            file_content = uploaded_file.read()
                            
                            # Procesar con el modelo de lenguaje avanzado
                            try:
                                processed_text = language_model.process_document(file_content, uploaded_file.name, {
                                    'tipo': doc_tipo,
                                    'fecha': doc_fecha.strftime("%Y-%m-%d"),
                                    'tema': doc_tema,
                                    'descripcion': doc_descripcion
                                })
                                
                                # Guardar en la base de datos
                                doc_retriever.subir_documento(
                                    nombre=uploaded_file.name,
                                    contenido=processed_text,
                                    tipo=doc_tipo,
                                    fecha=doc_fecha.strftime("%Y-%m-%d"),
                                    tema=doc_tema
                                )
                                
                                st.success("✅ Documento procesado y guardado correctamente.")
                                st.info(f"📊 Texto extraído: {len(processed_text):,} caracteres")
                                
                                # Mostrar preview
                                with st.expander("👀 Vista previa del contenido"):
                                    st.text_area("Contenido extraído", processed_text[:1000] + "...", height=200)
                                
                            except Exception as e:
                                st.error(f"❌ Error procesando archivo: {str(e)}")
                                st.info("💡 Asegúrate de que el archivo no esté corrupto y sea un formato válido.")
                    except Exception as e:
                        st.error(f"❌ Error procesando archivo: {str(e)}")

        # --- Tab de Documentos cargados ---
        with main_tabs[3]:
            st.header("📋 Documentos cargados")
            
            try:
                # Obtener documentos de la base de datos
                documentos = doc_retriever.obtener_documentos()
                
                if documentos:
                    st.success(f"✅ Se encontraron {len(documentos)} documentos cargados")
                    
                    # Filtros para documentos
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        filtro_tipo_docs = st.selectbox("Filtrar por tipo", ["Todos"] + list(set([doc.get('tipo', 'Sin tipo') for doc in documentos])))
                    with col2:
                        filtro_tema_docs = st.selectbox("Filtrar por tema", ["Todos"] + list(set([doc.get('tema', 'Sin tema') for doc in documentos if doc.get('tema')])))
                    with col3:
                        mostrar_contenido = st.checkbox("Mostrar contenido", value=False)
                    
                    # Aplicar filtros
                    documentos_filtrados = documentos
                    if filtro_tipo_docs != "Todos":
                        documentos_filtrados = [doc for doc in documentos_filtrados if doc.get('tipo') == filtro_tipo_docs]
                    if filtro_tema_docs != "Todos":
                        documentos_filtrados = [doc for doc in documentos_filtrados if doc.get('tema') == filtro_tema_docs]
                    

                    
                    st.info(f"📊 Mostrando {len(documentos_filtrados)} de {len(documentos)} documentos")
                    
                    # Mostrar documentos
                    for i, doc in enumerate(documentos_filtrados, 1):
                        # Verificar que el documento tenga un ID válido
                        if not doc.get('id'):
                            continue
                        with st.expander(f"📄 {doc.get('nombre', 'Sin nombre')} (ID: {doc.get('id', i)})"):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.write(f"**Tipo:** {doc.get('tipo', 'Sin tipo')}")
                                st.write(f"**Fecha:** {doc.get('fecha', 'Sin fecha')}")
                                st.write(f"**Tema:** {doc.get('tema', 'Sin tema')}")
                            with col2:
                                contenido = doc.get('contenido', '')
                                st.write(f"**Caracteres:** {len(contenido):,}")
                                st.write(f"**Palabras:** {len(contenido.split()):,}")
                                if doc.get('fecha_creacion'):
                                    st.write(f"**Cargado:** {doc.get('fecha_creacion')}")
                            
                            if mostrar_contenido:
                                st.markdown("**Contenido:**")
                                st.text_area(f"Contenido del documento {i}", contenido, height=200, key=f"content_{i}")
                            
                            # Botones de acción
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                if st.button("🔍 Buscar similar", key=f"search_similar_{i}"):
                                    st.info("Funcionalidad de búsqueda de documentos similares en desarrollo")
                            with col2:
                                if st.button("📊 Analizar", key=f"analyze_{i}"):
                                    st.info("Funcionalidad de análisis de documentos en desarrollo")
                            with col3:
                                doc_id = doc.get('id')
                                doc_name = doc.get('nombre', 'Sin nombre')
                                
                                if st.button("🗑️ Eliminar", key=f"delete_{doc_id}", help=f"Eliminar documento ID: {doc_id}"):
                                    with st.spinner(f"Eliminando documento '{doc_name}'..."):
                                        try:
                                            # Verificar que el ID existe
                                            if doc_id is None:
                                                st.error("❌ ID de documento no válido")
                                                continue
                                            
                                            # Eliminar de la base de datos
                                            resultado = doc_retriever.eliminar_documento(doc_id)
                                            
                                            if resultado:
                                                st.success(f"✅ Documento '{doc_name}' (ID: {doc_id}) eliminado correctamente")
                                                # Esperar un momento antes de recargar
                                                import time
                                                time.sleep(1)
                                                st.rerun()
                                            else:
                                                st.error(f"❌ No se pudo eliminar el documento ID: {doc_id}. Puede que ya no exista.")
                                                
                                        except Exception as e:
                                            st.error(f"❌ Error eliminando documento ID {doc_id}: {str(e)}")
                                            import traceback
                                            st.code(traceback.format_exc())
                    
                    # Estadísticas
                    with st.expander("📈 Estadísticas de documentos"):
                        tipos = {}
                        temas = {}
                        total_chars = 0
                        total_words = 0
                        
                        for doc in documentos:
                            tipo = doc.get('tipo', 'Sin tipo')
                            tema = doc.get('tema', 'Sin tema')
                            contenido = doc.get('contenido', '')
                            
                            tipos[tipo] = tipos.get(tipo, 0) + 1
                            temas[tema] = temas.get(tema, 0) + 1
                            total_chars += len(contenido)
                            total_words += len(contenido.split())
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**Por tipo:**")
                            for tipo, count in tipos.items():
                                st.write(f"- {tipo}: {count}")
                        with col2:
                            st.write("**Por tema:**")
                            for tema, count in temas.items():
                                st.write(f"- {tema}: {count}")
                        
                        st.write(f"**Total:** {len(documentos)} documentos, {total_chars:,} caracteres, {total_words:,} palabras")
                        
                else:
                    st.info("📝 No hay documentos cargados aún. Ve a la pestaña 'Cargar documento' para agregar algunos.")
                    
            except Exception as e:
                st.error(f"❌ Error obteniendo documentos: {str(e)}")
                st.info("💡 Asegúrate de que la base de datos esté funcionando correctamente.")

        # --- Tab de Historial ---
        with main_tabs[4]:
            st.header("📊 Historial de preguntas y respuestas")
            
            # Combinar historial de chat con historial general
            all_history = st.session_state.get('chat_history', []) + st.session_state.get('qa_history', [])
            
            if all_history:
                st.success(f"📝 Se encontraron {len(all_history)} preguntas en el historial")
                
                # Filtros para el historial
                col1, col2 = st.columns(2)
                with col1:
                    filtro_historial = st.selectbox("Filtrar por tipo", ["Todos", "Chat", "General"], index=0)
                with col2:
                    mostrar_referencias = st.checkbox("Mostrar referencias", value=False)
                
                # Aplicar filtros
                historial_filtrado = all_history
                if filtro_historial == "Chat":
                    historial_filtrado = st.session_state.get('chat_history', [])
                elif filtro_historial == "General":
                    historial_filtrado = st.session_state.get('qa_history', [])
                
                st.info(f"📊 Mostrando {len(historial_filtrado)} de {len(all_history)} preguntas")
                
                # Mostrar historial
                for i, item in enumerate(reversed(historial_filtrado), 1):
                    with st.expander(f"💬 Pregunta {len(historial_filtrado) - i + 1}: {item['pregunta'][:50]}..."):
                        st.markdown(f"**👤 Pregunta:** {item['pregunta']}")
                        st.markdown(f"**🤖 Respuesta:** {item['respuesta']}")
                        
                        if mostrar_referencias and item.get('referencias'):
                            st.markdown("**📚 Referencias:**")
                            for j, ref in enumerate(item['referencias'], 1):
                                st.code(f"Referencia {j}: {ref[:200]}...", language="markdown")
                        
                        if item.get('filtros'):
                            st.markdown("**🔍 Filtros aplicados:**")
                            filtros = item['filtros']
                            if filtros.get('tipo'):
                                st.write(f"- Tipo: {filtros['tipo']}")
                            if filtros.get('fecha'):
                                st.write(f"- Fecha: {filtros['fecha']}")
                            if filtros.get('tema'):
                                st.write(f"- Tema: {filtros['tema']}")
                
                # Botón para descargar historial completo
                if st.button("📥 Descargar historial completo"):
                    historial_text = ""
                    for i, item in enumerate(reversed(all_history), 1):
                        historial_text += f"--- Pregunta {i} ---\n"
                        historial_text += f"Pregunta: {item['pregunta']}\n"
                        historial_text += f"Respuesta: {item['respuesta']}\n"
                        if item.get('referencias'):
                            historial_text += f"Referencias: {item['referencias']}\n"
                        historial_text += "\n"
                    
                    st.download_button(
                        label="📥 Descargar historial completo",
                        data=historial_text,
                        file_name="historial_teologia_avanzado.txt",
                        mime="text/plain"
                    )
            else:
                st.info("📝 No hay preguntas en el historial aún. ¡Comienza a hacer preguntas en la pestaña 'Chat Avanzado'!")

        # --- Tab de Configuración ---
        with main_tabs[5]:
            st.header("⚙️ Configuración del Sistema")
            
            # Información del sistema
            st.subheader("🔧 Información Técnica")
            try:
                stats = language_model.get_stats()
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**📊 Estadísticas:**")
                    st.write(f"- Documentos totales: {stats.get('total_documents', 0)}")
                    st.write(f"- Conversaciones: {stats.get('conversations', 0)}")
                    st.write(f"- Modelo de embeddings: {stats.get('embedding_model', 'N/A')}")
                
                with col2:
                    st.write("**🔍 Capacidades:**")
                    st.write(f"- Re-ranking: {'✅ Disponible' if stats.get('reranker_available', False) else '❌ No disponible'}")
                    st.write(f"- Búsqueda híbrida: ✅ Disponible")
                    st.write(f"- Persistencia: ✅ Disponible")
                
                # Documentos cargados
                if stats.get('document_titles'):
                    st.subheader("📚 Documentos en el Sistema")
                    for title in stats['document_titles']:
                        st.write(f"- {title}")
                
            except Exception as e:
                st.error(f"Error obteniendo estadísticas: {e}")
            
            # Conversaciones guardadas
            st.subheader("💾 Conversaciones Guardadas")
            try:
                conversations = language_model.get_conversations()
                if conversations:
                    for conv in conversations:
                        with st.expander(f"📝 {conv['title'][:50]}..."):
                            st.write(f"**ID:** {conv['id']}")
                            st.write(f"**Creada:** {conv.get('created_at', 'N/A')}")
                            st.write(f"**Actualizada:** {conv.get('updated_at', 'N/A')}")
                            
                            # Botón para cargar conversación
                            if st.button(f"Cargar conversación {conv['id']}", key=f"load_conv_{conv['id']}"):
                                history = language_model.get_conversation_history(conv['id'])
                                st.session_state.chat_history = []
                                for msg in history:
                                    if msg['role'] == 'user':
                                        st.session_state.chat_history.append({
                                            'pregunta': msg['content'],
                                            'respuesta': '',
                                            'referencias': []
                                        })
                                    elif msg['role'] == 'assistant':
                                        if st.session_state.chat_history:
                                            st.session_state.chat_history[-1]['respuesta'] = msg['content']
                                st.success("Conversación cargada correctamente")
                                st.rerun()
                else:
                    st.info("No hay conversaciones guardadas")
            except Exception as e:
                st.error(f"Error cargando conversaciones: {e}")

    except Exception as e:
        st.error(f"Error general en la aplicación: {str(e)}")
        st.info("💡 Intenta recargar la página o contacta al administrador.")

if __name__ == "__main__":
    main_app()