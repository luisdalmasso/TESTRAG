flowchart TD
    A[Usuario envía pregunta o documento]
    B[LanguageModel]
    C[AdvancedRAGService]
    D[AdvancedEmbeddingService]
    E[AdvancedVectorStore]
    F[AdvancedDocumentProcessor]
    G[AdvancedLLMService]
    H[Respuesta al usuario]

    A --> B
    B --> C
    C -->|Si es documento| F
    F --> D
    D --> E
    E --> C
    C -->|Si es pregunta| D
    D --> E
    E --> C
    C --> G
    G --> H