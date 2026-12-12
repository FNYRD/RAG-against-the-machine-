# search service
## Probado
### test_search.py
- test_search_devuelve_search_output_con_minimal_source (outputs: SearchService.search): search devuelve un SearchOutput cuyas fuentes son una lista de MinimalSource.
- test_k_cero_devuelve_lista_vacia (outputs: SearchService.search): k = 0 devuelve una lista vacía.
- test_servicio_creado_antes_del_indice_lo_encuentra_despues (outputs: SearchService): un servicio creado sin índice falla con "run index first" y encuentra el índice creado después.
- test_lexico_coincide_con_bm25_ranking (acceptance MUST 1): lexical devuelve las fuentes en el orden de Bm25Ranking.
- test_semantico_coincide_con_semantic_ranking (acceptance MUST 1, constraints 7): semantic devuelve las fuentes en el orden de SemanticRanking.
- test_hibrido_coincide_con_hybrid_ranking (acceptance MUST 1): hybrid devuelve las fuentes en el orden de HybridRanking.
- test_lexico_solo_devuelve_chunks_con_palabras_de_la_query (acceptance MUST 1): con k = N, lexical no añade chunks sin palabras de la query.
- test_k_mayor_que_n_devuelve_como_maximo_n (acceptance MUST 1): con k > N cada método devuelve como mucho N fuentes.
- test_fuente_de_2000_caracteres_se_devuelve_sin_recortar (prohibitions 2, constraints 2): un chunk de 2000 caracteres sale entero y nunca más ancho.
- test_acierto_de_cache_no_carga_el_indice (acceptance MUST 1): un acierto de caché devuelve la misma lista aunque los archivos del índice estén dañados.
- test_acierto_de_cache_semantico_no_crea_embedder (acceptance MUST 1, definition c1): un acierto de caché semántico no crea el Embedder.
- test_cache_no_mezcla_metodos (constraints 13): semantic no recibe la entrada de caché guardada por lexical para la misma query.
- test_cache_no_mezcla_k (constraints 13): una búsqueda con k = 1 no recibe la entrada guardada con k = 2.
- test_reindexado_no_sirve_la_cache_de_la_version_vieja (constraints 13): tras reindexar, la misma query se recalcula con la versión nueva.
- test_reindexado_borra_la_cache_de_la_version_vieja (constraints 13): tras buscar en la versión nueva no queda la carpeta de caché de la versión borrada.
- test_k_negativo_rechazado (acceptance MUST 2): k < 0 lanza ValidationError con "k must be >= 0".
- test_query_vacia_o_solo_espacios_rechazada (acceptance MUST 2): una query vacía o solo de espacios lanza ValidationError con "query must not be empty".
- test_metodo_desconocido_rechazado (acceptance MUST 2): un método desconocido o mal escrito lanza ValidationError con "method must be lexical, semantic or hybrid".
- test_search_input_estricto_no_convierte_tipos (outputs: SearchInput): un tipo no aceptado en cualquier campo lanza ValidationError sin convertirlo.
- test_search_input_sin_campo_obligatorio_rechazado (definition): falta de cualquier campo, incluido processed_dir, lanza ValidationError.
- test_sin_indice_run_index_first (acceptance MUST 2): con la carpeta procesada ausente o vacía lanza FileNotFoundError "run index first".
- test_sin_indice_no_crea_nada_en_la_carpeta_procesada (acceptance MUST 2): el error de índice ausente no crea la carpeta procesada.
- test_query_sin_terminos_indexados_rechazada (acceptance MUST 2): una query sin términos indexados o solo de stop words lanza ValueError en los tres métodos.
- test_query_sin_terminos_no_guarda_en_cache (acceptance MUST 2): la query sin sentido no escribe ninguna entrada de caché.
- test_sin_vectores_metodo_no_disponible (acceptance MUST 3, MUST NOT 2): semantic o hybrid sin vectores lanza RuntimeError "embeddings not computed yet".
- test_sin_modelo_metodo_no_disponible (acceptance MUST 3, MUST NOT 2): semantic o hybrid sin modelo lanza RuntimeError con el mensaje del Embedder.
- test_vectores_ilegibles_metodo_no_disponible (acceptance MUST 3): vectors.npy dañado lanza RuntimeError con el motivo de StoreKeeper.
- test_metodo_fallido_no_guarda_en_cache (acceptance MUST NOT 2): el fallo semántico no deja ninguna entrada en la caché.
- test_embedder_se_crea_una_vez_en_varias_busquedas (definition): el Embedder se crea una sola vez para varias búsquedas semantic y hybrid del mismo servicio.
- test_lexico_no_crea_embedder (definition p3): lexical no crea el Embedder.
- test_k_mayor_que_n_registra_results_n_n (acceptance MUST 5): k > N registra una vez el info "results 4/4".
- test_k_igual_a_n_no_registra_results_n_n (acceptance MUST 5): con k = N no se registra "results N/N".
- test_pocos_chunks_registra_only_n_of_k (acceptance MUST 5): con menos chunks rankeados que k registra el warning "only 1 of 3".
- test_only_n_of_k_usa_min_k_n_cuando_k_supera_n (acceptance MUST 5): con k > N el warning cuenta sobre min(k, N).
- test_semantico_k_mayor_que_n_no_registra_only_n_of_k (acceptance MUST 5): semantic con k > N no registra "only n of k".
- test_version_que_no_carga_registra_warning_con_su_motivo (acceptance MUST 5): una versión que no carga deja un warning con el motivo de StoreKeeper.
- test_resultado_incompleto_no_se_guarda_y_repite_su_aviso (acceptance MUST NOT 3): un resultado con menos de k fuentes no se guarda y la segunda búsqueda repite su warning.
- test_k_mayor_que_n_no_se_guarda_y_repite_results_n_n (acceptance MUST NOT 3): con k > N el resultado no se guarda y la segunda búsqueda repite "results 4/4".
- test_search_no_escribe_en_stdout (acceptance MUST NOT 5): búsquedas con avisos y con error no escriben nada en stdout.

### test_search_dataset.py
- test_devuelve_preguntas_y_ruta_del_json (outputs: SearchService.search_dataset): devuelve un SearchDatasetOutput con el número de preguntas y la ruta save_directory/<nombre del dataset>.
- test_crea_save_directory_con_sus_padres (outputs: SearchService.search_dataset): una save_directory inexistente se crea con sus carpetas padre.
- test_muestra_barra_tqdm (outputs, constraints 4): muestra una barra tqdm con el progreso de las preguntas.
- test_search_dataset_input_rechaza_valores_y_tipos (outputs: SearchDatasetInput): k < 0, un método desconocido o un tipo no aceptado lanzan ValidationError.
- test_search_dataset_input_sin_campo_obligatorio_rechazado (definition): falta de cualquier campo lanza ValidationError.
- test_dataset_inexistente (acceptance MUST 2): un dataset_path ausente lanza FileNotFoundError "dataset_path not found" sin escribir salida.
- test_dataset_que_es_una_carpeta (acceptance MUST 2): un dataset_path que es carpeta lanza IsADirectoryError "dataset_path is a folder".
- test_json_malformado_con_linea_y_columna (acceptance MUST 2): un JSON cortado, con coma final o vacío lanza ValueError con su línea y columna.
- test_json_que_no_es_rag_dataset (acceptance MUST 2): un JSON válido que no es RagDataset lanza ValueError "<ruta> is not a RagDataset".
- test_save_directory_que_es_un_archivo (acceptance MUST 2): una save_directory que es un archivo lanza OSError "save_directory not usable".
- test_save_directory_inservible_se_comprueba_antes_de_buscar (outputs: SearchService.search_dataset): con save_directory inservible ninguna pregunta llega a la caché.
- test_dataset_sin_indice_run_index_first (acceptance MUST 2): un dataset con preguntas y sin índice lanza "run index first" sin escribir salida.
- test_dataset_inexistente_y_sin_indice_da_error_del_dataset (definition p1): con dataset ausente y sin índice gana el error del dataset.
- test_save_directory_inservible_y_sin_indice_da_error_de_salida (definition p1): con save_directory inservible y sin índice gana el error de la carpeta de salida.
- test_sin_vectores_no_procesa_ninguna_pregunta (acceptance MUST 3): semantic o hybrid sin vectores lanza RuntimeError sin procesar preguntas ni escribir archivo.
- test_sin_modelo_no_procesa_ni_la_pregunta_vacia (acceptance MUST 3): sin modelo lanza RuntimeError sin registrar ni el aviso de la pregunta vacía inicial.
- test_json_escrito_valida_como_student_search_results (acceptance MUST 4, constraints 5): el JSON valida como StudentSearchResults con k, file_hashes, index_version, max_chunk_size, method y processed_dir correctos.
- test_unico_archivo_sin_temporales (acceptance MUST 4): en save_directory queda solo el JSON, sin temporales.
- test_resultados_coinciden_con_search (definition p5): cada pregunta da las mismas fuentes que search, en el orden del dataset.
- test_preguntas_answered_tambien_se_buscan (acceptance MUST 4): un dataset de AnsweredQuestions se busca y su answer no pasa al JSON.
- test_pregunta_vacia_queda_sin_fuentes_con_warning (acceptance MUST 4, MUST 5): una pregunta vacía queda sin fuentes y deja un warning con su question_id.
- test_pregunta_sin_sentido_queda_sin_fuentes_con_warning (acceptance MUST 4, MUST 5): una pregunta sin términos indexados queda sin fuentes, deja un warning y el resto sigue.
- test_question_id_repetido_se_salta_y_se_queda_el_primero (acceptance MUST 4): un question_id repetido se salta y se conserva la primera aparición.
- test_question_id_repetido_deja_warning (acceptance MUST 5): la pregunta saltada deja un warning con su question_id.
- test_dataset_vacio_sin_indice_da_resultado_vacio (acceptance MUST 4): un dataset vacío sin índice da search_results vacío con index_version y max_chunk_size nulos.
- test_dataset_vacio_registra_0_questions (acceptance MUST 5): un dataset vacío registra el warning "0 questions".
- test_dataset_vacio_semantico_sin_vectores_no_falla (definition p1): un dataset vacío con semantic o hybrid sin vectores escribe una salida vacía válida.
- test_segunda_ejecucion_reemplaza_el_json (acceptance MUST 4): una segunda ejecución deja solo el resultado nuevo.
- test_segunda_ejecucion_sirve_desde_cache (definition p5): la segunda ejecución sirve de la caché cada pregunta con k fuentes.
- test_embedder_se_crea_una_vez_por_comando (definition): el Embedder se crea una sola vez para todas las preguntas.
- test_results_n_n_una_vez_por_ejecucion (acceptance MUST 5): con k > N el info "results 4/4" sale una sola vez por ejecución.
- test_only_n_of_k_lleva_el_question_id (acceptance MUST 5): el warning "only n of k" de una pregunta lleva su question_id.
- test_fallo_de_escritura_no_deja_archivo_a_medias (acceptance MUST NOT 4): un disco lleno al publicar el JSON lanza OSError y no deja restos.
- test_fallo_de_escritura_conserva_el_json_anterior (acceptance MUST NOT 4): si falla la reescritura, el JSON anterior queda intacto.
- test_ctrl_c_al_escribir_no_deja_archivo_a_medias (acceptance MUST NOT 4): Ctrl+C al publicar el JSON relanza KeyboardInterrupt y no deja restos.
- test_search_dataset_no_escribe_en_stdout (acceptance MUST NOT 5): una ejecución con avisos no escribe nada en stdout.
- test_no_escribe_en_las_rutas_por_defecto (prohibitions 3): solo escribe en las rutas recibidas, nada en el directorio actual.

### test_active_index.py
- test_devuelve_active_index_output (outputs: SearchService.active_index): devuelve un ActiveIndexOutput con active booleano.
- test_con_indice_activo (outputs: SearchService.active_index): con una versión activa legible da active True y failure None.
- test_sin_indice (outputs: SearchService.active_index): con la carpeta procesada ausente o vacía da active False y failure None.
- test_sin_indice_no_crea_la_carpeta_procesada (definition p6): consultar el índice no crea la carpeta procesada.
- test_version_que_no_carga_da_su_motivo (delivers en4): si la última versión no cargó, failure es el motivo de StoreKeeper.
- test_active_index_input_estricto (outputs: ActiveIndexInput): un tipo no aceptado en processed_dir lanza ValidationError.

### test_estructura.py
- test_ningun_otro_archivo_nombra_un_retriever_concreto (acceptance MUST NOT 1, constraints 9): fuera de search_service.py y los archivos de retriever ningún archivo de src/ nombra un retriever concreto.
- test_servicio_y_retrievers_no_imprimen_ni_salen (acceptance MUST NOT 5): el servicio y los retrievers no usan print, exit ni SystemExit.

## TESTS:
### 1. Con vectors.npy dañado, semantic e hybrid responden "run index first"
- Línea que lo rompe: src/services/search_service.py:274 → raise FileNotFoundError(NO_INDEX_MESSAGE)
- Por qué: StoreKeeper no entrega la versión cuando vectors.npy no se puede leer, y el servicio trata ese caso como si no hubiera índice.
- Tests que fallan:
  - test_vectores_ilegibles_metodo_no_disponible[semantic] (acceptance MUST 3): sale el error de índice ausente. search recibió SearchInput(k=2, query="fp8 quantization", method="semantic") → FileNotFoundError: run index first
  - test_vectores_ilegibles_metodo_no_disponible[hybrid] (acceptance MUST 3): sale el error de índice ausente. search recibió SearchInput(k=2, query="fp8 quantization", method="hybrid") → FileNotFoundError: run index first

Resuelto: pasan todos los tests (2026-12-11).
