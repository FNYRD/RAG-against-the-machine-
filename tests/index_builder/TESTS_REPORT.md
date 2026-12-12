# index builder

## Probado

### test_models.py
- test_index_input_keeps_resolved_cli_values (salidas: IndexInput): IndexInput conserva tal cual los cuatro valores resueltos por la CLI.
- test_index_input_rejects_wrong_type_without_converting (aceptación MUST 1, restricciones 5, descripciones 3): cada campo de IndexInput con None, Path, bytes, int, float, bool o un número en str lanza ValidationError sin convertir.
- test_index_input_rejects_missing_field (aceptación MUST 1): falta cualquiera de los cuatro campos y lanza ValidationError.
- test_index_input_out_of_range_size_carries_message (aceptación MUST 1, prohibiciones 2): max_chunk_size -1, 0, 2001 y 3000 lanzan ValidationError con "max_chunk_size must be between 1 and 2000".
- test_index_input_accepts_size_limits (aceptación MUST 1): max_chunk_size 1 y 2000 se aceptan.
- test_index_input_ignores_unknown_cli_option (salidas: IndexInput): una opción desconocida como method se ignora y no queda en el modelo.
- test_background_input_rejects_wrong_type (salidas: BackgroundInput): processed_dir o version de tipo incorrecto lanzan ValidationError.
- test_embed_version_input_accepts_empty_old_vectors (salidas: EmbedVersionInput): old_vectors vacío se acepta.
- test_embed_version_input_rejects_pair_given_as_list (salidas: EmbedVersionInput): un par (hash, matrices) dado como lista lanza ValidationError.
- test_embed_version_input_rejects_missing_old_vectors (salidas: EmbedVersionInput): sin old_vectors lanza ValidationError.
- test_output_tuples_have_documented_fields (salidas: IndexOutput y EmbedVersionOutput): los nombres y el orden de los campos son los documentados.

### test_build.py
- test_returns_index_output_with_typed_fields (salidas: IndexBuilder.build): build devuelve un IndexOutput con cada campo del tipo documentado.
- test_version_is_the_one_named_by_active (aceptación MUST 2): version es la que nombra ACTIVE.
- test_version_name_carries_max_chunk_size (salidas: IndexBuilder.build): el nombre de la versión es v<generación>_<max_chunk_size>.
- test_chunks_counts_every_chunk_of_active_version (aceptación MUST 2): chunks es el número de chunks de la versión activa.
- test_reprocessed_plus_copied_counts_files_of_version (aceptación MUST 2): reprocessed más copied es el número de archivos de la versión, sin contar saltados ni vacíos.
- test_first_build_reprocesses_every_non_empty_file (aceptación MUST 2): la primera construcción trocea los 4 archivos no vacíos, no copia ninguno y no está al día.
- test_first_build_has_no_load_failure (salidas: IndexOutput): load_failure es None sin versión previa.
- test_returns_processed_dir_as_given (salidas: IndexOutput): processed_dir es la carpeta procesada recibida.
- test_clean_corpus_reports_no_warning (salidas: IndexOutput): sin problemas, non_permission_dir es [] y skipped es {}.
- test_lists_folder_without_read_permission (aceptación MUST 2): una carpeta sin permiso de lectura aparece en non_permission_dir.
- test_skips_non_utf8_file_with_reason (aceptación MUST 2): un archivo latin-1 aparece en skipped con "not UTF-8".
- test_skips_unreadable_file_with_no_permission_reason (aceptación MUST 2): un archivo sin permiso aparece en skipped con "no permission".
- test_empty_file_is_neither_indexed_nor_skipped (salidas del bloque 4): un archivo vacío no está en la versión ni en skipped.
- test_indexes_py_md_and_txt_and_nothing_else (restricciones 10): solo se indexan .py, .md y .txt; .yml, .rst, .jinja, .pyc y una carpeta llamada api.md se ignoran.
- test_identical_files_in_two_packages_are_both_indexed (descripciones 1): dos __init__.py con el mismo contenido en paquetes distintos se indexan los dos.
- test_minimum_max_chunk_size_gives_one_character_chunks (aceptación MUST 1): con max_chunk_size 1 ningún chunk pasa de 1 carácter.
- test_long_single_line_gives_chunks_within_max_size (prohibiciones 2): una línea de unos 4800 caracteres da chunks de 2000 caracteres como máximo.
- test_bm25_covers_every_chunk_of_version (descripciones 1): los datos BM25 de la versión cubren todos sus chunks.
- test_creates_missing_processed_dir_parents (salidas del bloque 7): una carpeta procesada con padres inexistentes se crea y queda con la versión activa.
- test_same_builder_keeps_processed_folders_apart (proceso): un mismo IndexBuilder no pasa estado de una carpeta procesada a otra.
- test_writes_nothing_to_stdout_or_stderr (aceptación MUST NOT 1): build no escribe nada en stdout ni stderr.
- test_leaks_no_resource (restricciones 16): build no deja ResourceWarning de archivos, tuberías ni procesos.
- test_leaves_default_folders_untouched (prohibiciones 3): build y su proceso de fondo no tocan data/processed ni logs por defecto.
- test_missing_raw_dir_raises_not_found_message (aceptación MUST 5): una carpeta raw inexistente lanza FileNotFoundError "<raw_dir> not found or empty".
- test_missing_raw_dir_does_not_create_processed_dir (aceptación MUST 5): con raw inexistente no se crea la carpeta procesada.
- test_raw_dir_that_is_a_file_raises_not_found_message (aceptación MUST 5, prohibiciones 5): un archivo dado como raw lanza FileNotFoundError con el mensaje exacto.
- test_only_empty_files_raises_not_found_message (aceptación MUST 5): si todos los archivos están vacíos lanza FileNotFoundError con el mensaje exacto.
- test_only_non_utf8_files_raises_not_found_message (aceptación MUST 5): si todos los archivos se saltan lanza FileNotFoundError con el mensaje exacto.
- test_only_locked_folder_message_names_it (salidas: IndexBuilder.build): con solo una carpeta bloqueada el mensaje termina con " (no permission: ...benchmarks)".
- test_emptied_raw_keeps_previous_version_unchanged (aceptación MUST 5): si raw se queda sin archivos, la carpeta procesada queda igual byte a byte.
- test_memory_error_in_chunking_raises_message (aceptación MUST 5): un MemoryError al trocear sale con "index failed: the machine ran out of memory".
- test_memory_error_in_chunking_does_not_create_processed_dir (aceptación MUST 5): tras ese MemoryError la carpeta procesada no se crea.
- test_memory_error_in_bm25_keeps_previous_version_unchanged (aceptación MUST 5): un MemoryError en BM25 deja la carpeta procesada igual byte a byte.
- test_keyboard_interrupt_goes_up_unchanged (salidas: IndexBuilder.build): Ctrl+C sube como KeyboardInterrupt.
- test_verification_failure_goes_up_unchanged (salidas: IndexBuilder.build): el RuntimeError "index verification failed: ..." sube sin cambiar.
- test_read_only_processed_dir_raises_os_error (salidas: IndexBuilder.build): una carpeta procesada de solo lectura lanza OSError.
- test_processed_dir_that_is_a_file_raises_os_error (salidas: IndexBuilder.build, prohibiciones 5): un archivo dado como carpeta procesada lanza OSError.

### test_incremental.py
- test_second_run_returns_same_version_up_to_date (aceptación MUST 3): con los mismos archivos devuelve la misma versión, up_to_date True y reprocessed 0.
- test_second_run_copies_every_file (aceptación MUST 2 y 3): con los mismos archivos copied es el número de archivos.
- test_second_run_on_same_builder_is_up_to_date (aceptación MUST 3): dos llamadas seguidas al mismo IndexBuilder dan up_to_date True.
- test_raw_dir_written_differently_is_up_to_date (aceptación MUST 3): la carpeta raw escrita en relativo y con barra final da up_to_date True.
- test_touched_file_without_change_is_up_to_date (descripciones 2): cambiar solo la fecha de modificación da up_to_date True.
- test_one_changed_file_is_the_only_reprocessed (aceptación MUST 3): tras cambiar un archivo, reprocessed es 1 y copied 3.
- test_one_changed_file_activates_new_version (aceptación MUST 2 y 3): un corpus cambiado activa una versión nueva y no está al día.
- test_added_file_is_the_only_reprocessed (descripciones 2): un documento añadido es el único troceado y los otros 4 se copian.
- test_removed_file_leaves_the_version (descripciones 2): un archivo borrado no queda en la versión nueva.
- test_bm25_covers_copied_and_reprocessed_chunks (descripciones 2): los datos BM25 de la versión incremental cubren todos sus chunks.
- test_unchanged_files_keep_their_vectors (aceptación MUST 3): tras cambiar un archivo, los 3 sin cambios tienen los mismos vectores que en la versión previa.
- test_new_max_chunk_size_reprocesses_every_file (aceptación MUST NOT 2): otro max_chunk_size trocea los 4 archivos y no copia ninguno.
- test_back_to_previous_max_chunk_size_reactivates_it (salidas del bloque 7): volver al max_chunk_size anterior reactiva su versión.
- test_vectors_after_new_max_chunk_size_match_new_chunks (aceptación MUST NOT 2): los vectores tras cambiar max_chunk_size son exactamente los de los chunks nuevos.
- test_other_embedding_model_reprocesses_every_file (aceptación MUST NOT 2): una versión previa con otro modelo de embeddings no se reutiliza.
- test_damaged_previous_version_reports_load_failure (salidas: IndexOutput): con chunks.json dañado, load_failure es un texto no vacío.
- test_damaged_previous_version_reprocesses_every_file (aceptación MUST NOT 2): con la versión previa dañada se trocean los 4 archivos y no se copia ninguno.
- test_active_naming_deleted_version_rebuilds_loadable_version (aceptación MUST NOT 2): si ACTIVE nombra una carpeta borrada, se construye una versión cargable y activa.
- test_leftovers_of_killed_build_are_removed (restricciones 11): v_writing y ACTIVE.tmp de una construcción matada se eliminan.
- test_interrupted_build_keeps_previous_active_version (restricciones 11): Ctrl+C a mitad deja la carpeta procesada igual byte a byte.
- test_previous_active_version_loads_after_interrupted_build (restricciones 11): tras Ctrl+C, ACTIVE sigue nombrando la versión previa y se carga.
- test_chunks_of_copied_files_keep_their_ids (salidas: IndexOutput): los archivos copiados conservan los mismos ids de chunk.
- test_new_version_has_as_many_chunks_as_reported (aceptación MUST 2 y 3): en una construcción incremental chunks es el total de chunks de la versión.

### test_background.py
- test_pid_file_names_background_module_process (salidas: proceso de fondo): EMBEDDING.pid nombra un proceso vivo del módulo de fondo.
- test_background_runs_in_its_own_session (salidas: proceso de fondo): el proceso de fondo es líder de su propia sesión.
- test_background_adds_one_vector_entry_per_chunk (aceptación MUST 4): vectors.npy tiene una entrada por cada chunk de la versión activa.
- test_background_removes_pid_file_when_it_ends (salidas: proceso de fondo): EMBEDDING.pid desaparece al terminar el proceso.
- test_vectors_are_float32_rows_of_embedding_dimension (restricciones 7): cada matriz es float32 con al menos una fila de 384.
- test_version_settings_name_embedding_model (restricciones 7): la versión guarda all-MiniLM-L6-v2 como modelo de embeddings.
- test_background_adds_vectors_without_gpu (restricciones 18): con CUDA_VISIBLE_DEVICES vacío se añaden los vectores.
- test_new_build_stops_running_background (aceptación MUST 4): una construcción nueva detiene el proceso de fondo en marcha.
- test_new_build_starts_new_background (aceptación MUST 4): una construcción nueva lanza otro proceso de fondo con otro pid.
- test_new_build_vectors_go_to_new_active_version (aceptación MUST 4): los vectores van a la última versión activada y cubren sus chunks.
- test_up_to_date_build_launches_background (salidas: proceso de fondo): una construcción al día también lanza el proceso de fondo.
- test_up_to_date_build_keeps_existing_vectors (spec punto 4.1 caso 17): una versión que ya tiene vectores conserva vectors.npy idéntico.
- test_does_not_stop_unrelated_process_named_in_pid_file (aceptación MUST NOT 4): un sleep o un python ajeno con su pid en EMBEDDING.pid no se detiene.
- test_unusable_pid_file_does_not_block_build (restricciones 11): EMBEDDING.pid vacío, no numérico o de un proceso muerto no impide construir y lanzar un proceso de fondo.
- test_killed_background_leaves_version_lexical_only (restricciones 11): kill -9 al proceso de fondo deja la versión cargable y sin vectores.
- test_up_to_date_build_completes_vectors_after_killed_background (spec punto 4.1 caso 17): tras un proceso de fondo matado, la construcción siguiente al día añade todos los vectores.
- test_unavailable_model_leaves_version_lexical_only (restricciones 11): sin modelo en caché ni conexión, la versión queda sin vectores.
- test_failing_background_prints_no_traceback (prohibiciones 5): un fallo del proceso de fondo no muestra "Traceback" en stdout ni stderr.
- test_embed_version_adds_vectors_to_active_version (salidas: IndexBuilder.embed_version): sobre una versión activa sin vectores devuelve (version, True).
- test_embed_version_on_version_with_vectors_is_not_embedded (salidas: IndexBuilder.embed_version): sobre una versión que ya tiene vectores devuelve embedded False.
- test_embed_version_rejects_inactive_version (salidas: IndexBuilder.embed_version): una versión que ya no está activa lanza RuntimeError.
- test_embed_version_rejects_folder_without_active (salidas: IndexBuilder.embed_version): una carpeta procesada sin ACTIVE lanza RuntimeError.
- test_run_background_empty_stdin_raises_eof (salidas: IndexBuilder.run_background): stdin vacío lanza EOFError.
- test_run_background_truncated_stdin_raises (salidas: IndexBuilder.run_background): vectores antiguos cortados a la mitad lanzan EOFError o UnpicklingError.
- test_run_background_removes_own_pid_file_on_failure (salidas: IndexBuilder.run_background): si falla, borra EMBEDDING.pid cuando nombra al proceso actual.
- test_run_background_keeps_pid_file_of_newer_process (salidas: IndexBuilder.run_background): si falla, no borra EMBEDDING.pid cuando nombra a otro proceso.
- test_run_background_embeds_active_version (salidas: IndexBuilder.run_background): con un dict vacío en stdin devuelve (version, True).
- test_run_background_removes_own_pid_file_on_success (salidas: IndexBuilder.run_background): al terminar bien, borra EMBEDDING.pid cuando nombra al proceso actual.

### test_performance.py
- test_whole_corpus_lexical_build_takes_under_five_minutes (aceptación MUST NOT 3): la construcción léxica de todo el corpus en data/raw con max_chunk_size 2000 tarda menos de 5 minutos.
