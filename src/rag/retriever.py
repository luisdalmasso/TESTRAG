from typing import List, Dict, Optional
import json
import os
import sqlite3

class LeccionarioRetriever:
    """
    Gestiona la persistencia y recuperación de documentos estructurados.
    
    Esta clase es responsable de interactuar con una base de datos SQLite para
    almacenar y recuperar metadatos de documentos, así como su contenido completo.
    También maneja la carga de datos específicos como el leccionario.
    """
    def __init__(self, leccionario_data: str = None):
        """
        Inicializa el retriever, la conexión a la base de datos y carga los datos existentes.

        Args:
            leccionario_data (str, optional): Ruta al archivo JSON del leccionario. Defaults to None.
        """
        self.leccionario_data = self.load_leccionario(leccionario_data) if leccionario_data else {}
        self.db_path = "rag_docs.db"
        self._init_db()
        self.documentos = self._load_docs_from_db()

    def load_leccionario(self, leccionario_data: str) -> Dict:
        if not leccionario_data:
            return {}
        try:
            with open(leccionario_data, 'r', encoding='utf-8') as file:
                return json.load(file)
        except FileNotFoundError:
            return {}

    def get_lectura_del_dia(self, fecha: str) -> List[str]:
        return self.leccionario_data.get(fecha, [])

    def _init_db(self):
        """
        Inicializa la base de datos SQLite.
        
        Crea la tabla 'documentos' si no existe, definiendo el esquema para
        almacenar la información de los documentos.
        """
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS documentos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nombre TEXT NOT NULL,
            contenido TEXT,
            tipo TEXT,
            fecha TEXT,
            tema TEXT,
            fecha_creacion DATETIME DEFAULT CURRENT_TIMESTAMP
        )''')
        conn.commit()
        conn.close()

    def _load_docs_from_db(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("SELECT nombre, contenido, tipo, fecha, tema FROM documentos")
        rows = c.fetchall()
        conn.close()
        docs = []
        for row in rows:
            docs.append({
                "nombre": row[0],
                "contenido": row[1],
                "tipo": row[2],
                "fecha": row[3],
                "tema": row[4]
            })
        return docs

    def _save_doc_to_db(self, doc):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("INSERT INTO documentos (nombre, contenido, tipo, fecha, tema) VALUES (?, ?, ?, ?, ?)",
                  (doc["nombre"], doc["contenido"], doc["tipo"], doc["fecha"], doc["tema"]))
        conn.commit()
        conn.close()

    def subir_documento(self, nombre: str, contenido: str, tipo: str = "usuario", fecha: Optional[str] = None, tema: Optional[str] = None):
        """
        Guarda un nuevo documento en la base de datos y lo añade a la lista en memoria.

        Args:
            nombre (str): El nombre del documento o archivo.
            contenido (str): El texto completo extraído del documento.
            tipo (str, optional): La categoría del documento. Defaults to "usuario".
            fecha (Optional[str], optional): La fecha asociada al documento (formato YYYY-MM-DD). Defaults to None.
            tema (Optional[str], optional): La temática principal del documento. Defaults to None.
        """
        doc = {
            "nombre": nombre,
            "contenido": contenido,
            "tipo": tipo,
            "fecha": fecha,
            "tema": tema
        }
        self.documentos.append(doc)
        self._save_doc_to_db(doc)

    def cargar_documento_desde_archivo(self, filepath: str, tipo: str = "usuario", fecha: str = None, tema: str = None):
        with open(filepath, 'r', encoding='utf-8') as f:
            contenido = f.read()
        self.subir_documento(os.path.basename(filepath), contenido, tipo=tipo, fecha=fecha, tema=tema)

    def buscar_respuesta(self, pregunta: str, llm=None, fecha: Optional[str] = None, tipo: Optional[str] = None, tema: Optional[str] = None) -> str:
        contexto = ""
        # Añadir lecturas del día si se proporciona la fecha
        if fecha:
            lecturas = self.get_lectura_del_dia(fecha)
            if isinstance(lecturas, dict):
                lecturas = list(lecturas.values())
            contexto += " ".join(lecturas) + " "
        # Añadir documentos subidos filtrados
        docs_filtrados = self.documentos
        if tipo:
            docs_filtrados = [d for d in docs_filtrados if d["tipo"] == tipo]
        if tema:
            docs_filtrados = [d for d in docs_filtrados if d["tema"] and tema.lower() in d["tema"].lower()]
        if fecha:
            docs_filtrados = [d for d in docs_filtrados if d["fecha"] == fecha]
        if docs_filtrados:
            contexto += " ".join([d["contenido"] for d in docs_filtrados])
        if llm and contexto.strip():
            return llm.answer(pregunta, contexto)
        elif contexto.strip():
            return "Contexto disponible, pero no se proporcionó un LLM para generar la respuesta."
        else:
            return "No hay contexto disponible para responder la pregunta."

    def obtener_documentos(self) -> List[Dict]:
        """
        Recupera todos los documentos almacenados en la base de datos SQLite.

        Returns:
            List[Dict]: Una lista de diccionarios, donde cada diccionario representa un documento.
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, nombre, contenido, tipo, fecha, tema
                FROM documentos
                ORDER BY id DESC
            """)
            rows = cursor.fetchall()
            
            documentos = []
            for row in rows:
                documentos.append({
                    'id': row[0],
                    'nombre': row[1],
                    'contenido': row[2],
                    'tipo': row[3],
                    'fecha': row[4],
                    'tema': row[5],
                    'fecha_creacion': row[4]  # Usar fecha como fecha_creacion para compatibilidad
                })
            
            conn.close()
            return documentos
        except Exception as e:
            print(f"Error obteniendo documentos de DB: {e}")
            return []

    def obtener_documento_por_id(self, doc_id: int) -> Optional[Dict]:
        """
        Recupera un único documento de la base de datos usando su ID.

        Args:
            doc_id (int): El ID del documento a recuperar.

        Returns:
            Optional[Dict]: Un diccionario con los datos del documento si se encuentra, de lo contrario None.
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, nombre, contenido, tipo, fecha, tema
                FROM documentos
                WHERE id = ?
            """, (doc_id,))
            row = cursor.fetchone()
            
            if row:
                conn.close()
                return {
                    'id': row[0],
                    'nombre': row[1],
                    'contenido': row[2],
                    'tipo': row[3],
                    'fecha': row[4],
                    'tema': row[5],
                    'fecha_creacion': row[4]  # Usar fecha como fecha_creacion para compatibilidad
                }
            conn.close()
            return None
        except Exception as e:
            print(f"Error obteniendo documento {doc_id}: {e}")
            return None

    def eliminar_documento(self, doc_id: int) -> bool:
        """
        Elimina un documento de la base de datos usando su ID.

        Args:
            doc_id (int): El ID del documento a eliminar.

        Returns:
            bool: True si el documento fue eliminado exitosamente, False en caso contrario.
        """
        try:
            # Validar que el ID sea válido
            if doc_id is None or not isinstance(doc_id, (int, str)):
                print(f"ID de documento inválido: {doc_id}")
                return False
            
            # Convertir a entero si es string
            if isinstance(doc_id, str):
                try:
                    doc_id = int(doc_id)
                except ValueError:
                    print(f"No se puede convertir ID a entero: {doc_id}")
                    return False
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Verificar que el documento existe antes de eliminarlo
            cursor.execute("SELECT nombre FROM documentos WHERE id = ?", (doc_id,))
            doc_exists = cursor.fetchone()
            
            if not doc_exists:
                print(f"Documento con ID {doc_id} no existe")
                conn.close()
                return False
            
            # Eliminar el documento
            cursor.execute("DELETE FROM documentos WHERE id = ?", (doc_id,))
            conn.commit()
            
            rows_affected = cursor.rowcount
            conn.close()
            
            if rows_affected > 0:
                print(f"Documento ID {doc_id} eliminado exitosamente")
                # Actualizar la lista en memoria
                self.documentos = self._load_docs_from_db()
                return True
            else:
                print(f"No se eliminó ningún documento con ID {doc_id}")
                return False
                
        except Exception as e:
            print(f"Error eliminando documento {doc_id}: {e}")
            import traceback
            print(traceback.format_exc())
            return False