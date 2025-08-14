# Changelog

## [2.0.0] - 2024-01-XX

### ✅ **Mejoras Implementadas**

#### 🔧 **Correcciones de Errores**
- **Error de TF-IDF**: Corregido el error `max_df corresponds to < documents than min_df`
- **Error de HuggingFace**: Eliminado completamente el código problemático de HuggingFace
- **Problemas de memoria**: Simplificado el procesamiento de texto eliminando dependencias pesadas

#### 📁 **Soporte de Archivos Mejorado**
- **Tamaño máximo**: Aumentado de 2MB a **50MB**
- **Nuevos formatos**: Agregado soporte para `.doc` y `.docx`
- **Chunking automático**: Documentos grandes se dividen automáticamente
- **Procesamiento inteligente**: Manejo de diferentes formatos con metadatos

#### 🔍 **Búsqueda Semántica Avanzada**
- **Búsqueda vectorial**: FAISS para embeddings de alta dimensionalidad
- **Búsqueda por palabras clave**: Análisis de similitud basado en intersección de términos
- **Búsqueda híbrida**: Combinación inteligente de vectorial (70%) + palabras clave (30%)
- **Preprocesamiento mejorado**: Normalización, stop words, filtrado de palabras cortas
- **Configuración flexible**: Top-K, scores, método de búsqueda personalizable

#### 🎯 **Base de Conocimientos Expandida**
- **12 temas principales**: Eucaristía, Bautismo, Sacramentos, Trinidad, María, Papa, Iglesia, Oración, Confesión, Misa, Pecado, Gracia
- **Información detallada**: Definiciones, efectos, significados, frecuencia
- **Fallback inteligente**: Respuestas predefinidas de alta calidad

#### 🖥️ **Interfaz de Usuario Mejorada**
- **Nueva pestaña**: "Documentos cargados" para ver y gestionar documentos
- **Configuración avanzada**: Panel para ajustar parámetros de búsqueda
- **Filtros mejorados**: Por tipo, fecha, tema con interfaz intuitiva
- **Estadísticas**: Información detallada sobre documentos cargados
- **Visualización de scores**: Puntajes de similitud opcionales

#### 💾 **Gestión de Documentos**
- **Persistencia mejorada**: Base de datos SQLite con fecha de creación
- **Metadatos completos**: Tipo, fecha, tema, tamaño, caracteres
- **Búsqueda de documentos**: Filtros por tipo y tema
- **Estadísticas**: Conteo por tipo, tema, caracteres totales

#### 🔧 **Arquitectura Técnica**
- **Clase DocumentProcessor**: Procesamiento unificado de diferentes formatos
- **Clase DocumentChunker**: División inteligente de documentos grandes
- **Clase AdvancedSemanticSearch**: Búsqueda semántica con múltiples algoritmos
- **Manejo de errores**: Try-catch robusto en todas las operaciones
- **Logging mejorado**: Información detallada de procesos

### 📦 **Dependencias Actualizadas**
- **Agregadas**: `python-docx`, `docx2txt`, `PyPDF2`
- **Eliminadas**: `scikit-learn`, `nltk`, `jieba` (problemas de memoria)
- **Mantenidas**: `faiss-cpu`, `openai`, `streamlit`, `pandas`

### 🚀 **Nuevas Funcionalidades**
1. **Carga de documentos de hasta 50MB**
2. **Soporte para .doc y .docx**
3. **Búsqueda semántica híbrida**
4. **Visualización de documentos cargados**
5. **Configuración avanzada de búsqueda**
6. **Estadísticas de documentos**
7. **Base de conocimientos local expandida**

### 🔄 **Compatibilidad**
- **Backward compatible**: Funciona con documentos existentes
- **Fallback automático**: Si OpenAI falla, usa modelo local
- **Configuración opcional**: API keys no requeridas para funcionalidad básica

### 📈 **Rendimiento**
- **Búsqueda más rápida**: Algoritmos optimizados
- **Menor uso de memoria**: Eliminación de dependencias pesadas
- **Procesamiento eficiente**: Chunking automático para documentos grandes

---

## [1.0.0] - Versión inicial

### ✅ **Funcionalidades Básicas**
- Interfaz Streamlit básica
- Soporte para archivos .txt y .pdf hasta 2MB
- Búsqueda vectorial simple con FAISS
- Modelo local básico
- Base de datos SQLite simple 