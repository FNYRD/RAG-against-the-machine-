# embedder
## Probado
### test_embedder_models.py
- test_index_input_keeps_float32_old_matrix_unconverted (aceptación MUST 1): una matriz antigua float32 (filas, 384) se guarda sin convertir, con el mismo dtype y los mismos valores.
- test_index_input_rejects_old_matrix_not_float32 (aceptación MUST 1): una matriz antigua float64 o float16 lanza ValidationError en vez de convertirse.
- test_index_input_rejects_old_matrix_with_wrong_shape (aceptación MUST 1): las formas (0, 384), (384,), (1, 383), (2, 768), (384, 1) y (1, 1, 384) lanzan ValidationError.
- test_index_input_rejects_old_matrix_as_nested_list (salidas: EmbedIndexInput): una matriz dada como lista de listas lanza ValidationError.
- test_index_input_rejects_old_matrix_as_torch_tensor (salidas: EmbedIndexInput): una matriz dada como tensor de torch lanza ValidationError.
- test_index_input_rejects_pair_given_as_list (salidas: EmbedIndexInput): un par (hash, valor) dado como lista en new_index, new_added u old_vectors lanza ValidationError.
- test_index_input_rejects_missing_field (salidas: EmbedIndexInput): falta new_index, new_added u old_vectors y lanza ValidationError.
- test_index_input_rejects_hash_as_bytes (aceptación MUST 1): un hash de contenido en bytes lanza ValidationError.
- test_index_input_rejects_pair_without_chunks (salidas: EmbedIndexInput): un par incompleto (hash,) lanza ValidationError.
- test_index_input_accepts_chunk_given_as_dict (salidas: EmbedIndexInput): un dict con los campos de Chunk dentro de la lista se acepta como el Chunk equivalente.
- test_index_input_ignores_unknown_field (salidas: EmbedIndexInput): un campo desconocido (embedding_model) se ignora.
- test_index_input_accepts_every_dict_empty (salidas: EmbedIndexInput): los tres dicts vacíos se aceptan.
- test_question_input_accepts_empty_question (salidas: EmbedQuestionInput): la pregunta vacía se acepta.
- test_question_input_rejects_non_str_question (aceptación MUST 1): una pregunta None, int o bytes lanza ValidationError.
- test_question_input_rejects_missing_question (salidas: EmbedQuestionInput): sin el campo question lanza ValidationError.
- test_question_input_ignores_unknown_field (salidas: EmbedQuestionInput): un k enviado con la pregunta se ignora.
- test_index_output_is_named_tuple_with_vectors_field (salidas: EmbedIndexOutput): es un NamedTuple con un único campo vectors.
- test_question_output_is_named_tuple_with_vectors_field (salidas: EmbedQuestionOutput): es un NamedTuple con un único campo vectors.
- test_input_models_are_pydantic (restricciones 5): EmbedIndexInput y EmbedQuestionInput son modelos pydantic.
- test_embedding_dimension_is_384 (salidas: EMBEDDING_DIMENSION): la constante vale 384.
- test_window_tokens_is_254 (salidas: WINDOW_TOKENS): la constante vale 254.
- test_missing_model_message_text (salidas: MISSING_MODEL_MESSAGE): la constante tiene el texto exacto del error de modelo ausente.

### test_embedder_load.py
- test_missing_model_raises_file_not_found_error (aceptación MUST 5): sin el modelo en caché y sin conexión, crear un Embedder lanza FileNotFoundError.
- test_missing_model_error_says_run_make_install (aceptación MUST 5): el mensaje de ese error es exactamente el de la spec.
- test_missing_model_error_is_not_a_library_exception (restricciones 16): el error es el FileNotFoundError de builtins, no una excepción de la librería.
- test_model_is_loaded_once_per_embedder (salidas: Embedder(), restricciones 13): el modelo se carga una sola vez por objeto y no se recarga en las llamadas siguientes.
- test_loading_from_cache_opens_no_connection (salidas: Embedder()): con el modelo en caché, la carga no abre ninguna conexión de red.
- test_loading_writes_nothing_to_stdout_or_stderr (salidas: Embedder()): la carga no escribe nada en stdout ni en stderr.
- test_loading_opens_no_file_outside_library_cache (prohibiciones 4): la carga no abre ningún archivo fuera del código de las librerías y de la caché del modelo.
- test_model_runs_on_cpu (aceptación MUST NOT 4): el modelo, el device pedido a encode y todos sus pesos están en la CPU.
- test_works_on_machine_without_gpu (restricciones 18 y 7): sin CUDA ni MPS, el Embedder carga y da una fila (1, 384) para una pregunta.

### test_embed_index.py
- test_returns_embed_index_output (salidas: Embedder.embed_index): devuelve un EmbedIndexOutput.
- test_output_paths_are_the_new_index_paths_in_order (aceptación MUST 2): la salida tiene exactamente las rutas de new_index en su orden, sin la del archivo borrado.
- test_each_path_carries_its_new_index_hash (aceptación MUST 2): cada ruta lleva el hash de new_index, no el antiguo.
- test_each_path_has_exactly_one_key_per_chunk_id (aceptación MUST 2): cada ruta tiene una clave por id de chunk, y ninguna para el __init__.py vacío.
- test_changed_file_gets_the_vectors_of_its_new_text (aceptación MUST 2): un archivo de new_added con el mismo id de chunk recibe los vectores de su texto nuevo.
- test_unchanged_files_keep_their_old_matrices (aceptación MUST 2): los archivos sin cambios conservan sus matrices antiguas con array_equal.
- test_file_without_old_vectors_is_embedded (aceptación MUST 2, spec punto 4.1 caso 17, restricciones 17): un archivo sin cambios y sin vectores antiguos se vectoriza.
- test_unchanged_files_are_not_sent_to_the_model (aceptación MUST NOT 3): el texto de los archivos conservados nunca llega al modelo.
- test_empty_new_index_drops_every_old_vector (salidas: Embedder.embed_index): un new_index vacío da vectors vacío aunque haya vectores antiguos.
- test_all_empty_input_gives_empty_vectors (salidas: Embedder.embed_index): con los tres dicts vacíos da vectors vacío.
- test_file_emptied_by_an_edit_keeps_no_chunk_vectors (aceptación MUST 2): un archivo editado que queda sin chunks sale con su hash nuevo y sin matrices.
- test_chunk_window_count_at_token_limits (aceptación MUST 3): un chunk de 1, 254, 255, 508 y 509 tokens da 1, 1, 2, 2 y 3 ventanas.
- test_header_tokens_count_toward_the_windows (aceptación MUST 3): un texto de 254 tokens con cabecera da 2 ventanas.
- test_chunk_of_blank_lines_gives_one_window (salidas: Embedder.embed_index): un chunk de solo líneas en blanco da una ventana.
- test_every_matrix_is_float32_ndarray_with_384_columns (aceptación MUST 3): cada matriz de chunk es un ndarray float32 de 2 dimensiones con 384 columnas.
- test_every_matrix_has_one_row_per_254_token_window (aceptación MUST 3): las filas de cada chunk son los tokens de cabecera, salto de línea y texto divididos entre 254 y redondeados hacia arriba, mínimo 1.
- test_every_row_has_unit_length (aceptación MUST 3): cada fila tiene longitud 1 con tolerancia 1e-5.
- test_every_row_matches_the_reference_model (aceptación MUST 4): cada fila es igual, con tolerancia 1e-5, al vector de all-MiniLM-L6-v2 para el texto de su ventana.
- test_every_indexed_file_type_gets_vectors (descripciones 1): los chunks .py, .md y .txt reciben vectores.
- test_license_header_shared_by_two_files_is_embedded_in_both (aceptación MUST 2): la misma cabecera SPDX en dos archivos se vectoriza en cada uno con su propio id.
- test_input_is_not_changed_by_the_call (aceptación MUST NOT 2): new_index, new_added y las matrices de old_vectors son iguales a sus copias tras la llamada.
- test_same_input_twice_gives_equal_vectors (salidas: Embedder.embed_index): la misma entrada dos veces da vectores idénticos.
- test_output_is_accepted_as_old_vectors_of_the_next_run (salidas: entrega): la salida se acepta como old_vectors de la siguiente indexación.
- test_next_run_without_changes_returns_the_same_vectors (descripciones 2): una indexación sin cambios devuelve los mismos vectores guardados.
- test_next_run_with_one_edited_file_embeds_only_that_file (descripciones 2): tras editar una página, solo esa se vectoriza de nuevo y el resto se conserva.
- test_full_corpus_keeps_every_unchanged_matrix (aceptación MUST 2): con 65638 chunks, todas las matrices de los archivos sin cambios se conservan.
- test_full_corpus_sends_only_the_changed_file_to_the_model (aceptación MUST NOT 3): con 65638 chunks, solo el texto del archivo cambiado llega al modelo.
- test_full_corpus_gives_at_least_one_row_per_chunk (restricciones 7): con 65638 chunks, cada chunk tiene al menos una fila.
- test_embed_index_writes_nothing_to_stdout_or_stderr (aceptación MUST NOT 1): un chunk de más de 512 tokens no escribe nada en stdout ni en stderr.
- test_embed_index_opens_no_file_outside_library (aceptación MUST NOT 1, prohibiciones 3): embed_index no abre ningún archivo fuera del código de las librerías y de la caché del modelo.
- test_plain_dict_raises_attribute_error (salidas: Embedder.embed_index): un dict pasado sin el modelo lanza AttributeError.

### test_embed_question.py
- test_returns_embed_question_output (salidas: Embedder.embed_question): devuelve un EmbedQuestionOutput.
- test_short_question_gives_one_row (salidas: Embedder.embed_question): una pregunta corta da una fila (1, 384).
- test_docs_question_matches_reference_model (aceptación MUST 4): la fila de una pregunta de documentación es igual a la de all-MiniLM-L6-v2 con tolerancia 1e-5.
- test_code_question_matches_reference_model (descripciones 3): una pregunta de código con backticks y rutas es igual a la del modelo de referencia.
- test_empty_question_gives_the_row_of_the_empty_text (salidas: Embedder.embed_question): la pregunta vacía da la fila que el modelo da al texto vacío.
- test_question_window_count_at_token_limits (aceptación MUST 3): una pregunta de 1, 254, 255, 508 y 509 tokens da 1, 1, 2, 2 y 3 ventanas.
- test_pasted_log_rows_match_reference_windows (aceptación MUST 4): un log pegado largo da, por cada ventana, la fila del modelo de referencia.
- test_long_prose_question_is_cut_by_tokens_not_characters (salidas: Embedder.embed_question): una pregunta de más de 1000 caracteres y 254 tokens da una sola ventana.
- test_question_rows_are_float32_ndarray (aceptación MUST 3): la matriz de la pregunta es un ndarray float32.
- test_question_rows_have_unit_length (aceptación MUST 3): cada fila de la pregunta tiene longitud 1 con tolerancia 1e-5.
- test_odd_question_gives_its_windows_without_failing (prohibiciones 5): preguntas raras (signo de interrogación, solo blancos, emojis, carácter NUL, palabra de 1200 caracteres, acentos) dan sus ventanas sin fallar.
- test_same_question_twice_gives_equal_rows (salidas: Embedder.embed_question): la misma pregunta dos veces da filas idénticas.
- test_index_run_between_questions_does_not_change_rows (salidas: Embedder()): una indexación entre dos preguntas no cambia las filas de la pregunta.
- test_plain_str_raises_attribute_error (salidas: Embedder.embed_question): un str pasado sin el modelo lanza AttributeError.
- test_embed_question_writes_nothing_to_stdout_or_stderr (aceptación MUST NOT 1): una pregunta de más de 512 tokens no escribe nada en stdout ni en stderr.
- test_embed_question_opens_no_file_outside_library (aceptación MUST NOT 1, prohibiciones 3): embed_question no abre ningún archivo fuera del código de las librerías y de la caché del modelo.

### test_embedder_lint.py
- test_block_files_pass_mypy_with_subject_flags (restricciones 2): embedder.py, models.py y defaults.py pasan mypy con los flags del subject.
- test_block_files_pass_flake8 (restricciones 2): embedder.py, models.py y defaults.py pasan flake8.
