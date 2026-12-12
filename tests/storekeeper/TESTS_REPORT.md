# storekeeper
## Probado
### test_save_version.py
- test_first_save_creates_missing_processed_folder (salidas: StoreKeeper.save_version): el primer guardado crea la carpeta processed si no existe.
- test_first_save_returns_v1_not_up_to_date (aceptación MUST 1 c): sin versiones previas devuelve SaveVersionOutput con v1_120 y up_to_date False.
- test_first_save_writes_the_three_json_files (aceptación MUST 1 c): la versión nueva contiene exactamente chunks.json, bm25.json y settings.json.
- test_first_save_points_active_to_new_version (aceptación MUST 1 c): ACTIVE nombra la versión recién guardada.
- test_first_save_leaves_no_writing_folder_or_pointer_temp (aceptación MUST 1): tras guardar solo quedan ACTIVE y v1_120, sin v_writing ni ACTIVE.tmp.
- test_same_corpus_and_settings_already_active_is_up_to_date (aceptación MUST 1 a): mismo corpus y ajustes ya activos devuelve la misma versión con up_to_date True.
- test_same_corpus_and_settings_already_active_writes_nothing (aceptación MUST 1 a): en ese caso no se escribe ni modifica ningún archivo.
- test_existing_version_not_active_is_only_reactivated (aceptación MUST 1 a): una versión existente no activa solo se reactiva, sin tocar sus archivos y con up_to_date False.
- test_same_corpus_new_max_chunk_size_keeps_generation_and_others (aceptación MUST 1 b): mismo corpus con otro max_chunk_size crea v1_80 y conserva v1_120.
- test_same_corpus_and_size_without_model_creates_next_generation (salidas: StoreKeeper.save_version): mismo tamaño con embedding_model None (caso 15 del punto 4.1 de la spec) crea v2_120 y borra la generación anterior.
- test_settings_compared_by_content_not_by_folder_name (aceptación MUST 1 a): los ajustes se comparan por IndexSettings completo, modelo incluido, no por el nombre de carpeta.
- test_changed_hash_creates_next_generation (aceptación MUST 1 c): un hash cambiado crea v2_120.
- test_added_file_creates_next_generation (aceptación MUST 1 c): un archivo añadido crea la siguiente generación.
- test_removed_file_creates_next_generation (aceptación MUST 1 c): un archivo eliminado crea la siguiente generación.
- test_removed_empty_file_creates_next_generation (aceptación MUST 1 c): eliminar un archivo sin chunks también cuenta como cambio de corpus.
- test_corpus_change_deletes_every_version_of_older_generation (aceptación MUST 1 c): un cambio de corpus borra todas las versiones de la generación anterior.
- test_corpus_change_with_new_size_names_new_size (aceptación MUST 1 c): cambio de corpus y de tamaño a la vez da v2_2000 como única versión.
- test_returning_to_older_corpus_creates_new_generation (aceptación MUST 1 c): volver a un corpus anterior crea v3, no reutiliza v1.
- test_generation_above_nine_is_read_as_a_number (salidas: StoreKeeper.save_version): tras v10_120 la siguiente generación es v11_120.
- test_new_settings_in_later_generation_keep_its_number (aceptación MUST 1 b): ajustes nuevos en la generación 2 dan v2_80 y conservan v2_120.
- test_version_at_max_chunk_size_limit (prohibiciones 2): una versión con max_chunk_size 2000 y un chunk de 2000 caracteres se guarda y se recarga igual.
- test_version_at_minimum_max_chunk_size (salidas: Chunk): una versión con max_chunk_size 1 se guarda y se recarga igual.
- test_removes_leftover_writing_folder (aceptación MUST 5): elimina la carpeta v_writing de una ejecución muerta.
- test_removes_leftover_pointer_temp_file (aceptación MUST 5): elimina el ACTIVE.tmp de una ejecución muerta.
- test_removes_leftover_vectors_temp_file_of_every_version (aceptación MUST 5): elimina vectors.npy.tmp dentro de cada versión.
- test_cleanup_keeps_final_versions_and_pointer_untouched (aceptación MUST 5): la limpieza deja intactas las carpetas finales y ACTIVE.
- test_failed_verification_raises_runtime_error (aceptación MUST NOT 1): una verificación fallida lanza RuntimeError con "index verification failed".
- test_failed_first_verification_leaves_no_version_and_no_pointer (aceptación MUST NOT 1): si falla la primera verificación no queda ninguna versión ni ACTIVE.
- test_failed_verification_keeps_store_unchanged (aceptación MUST NOT 1): si falla la verificación el almacén queda idéntico y la versión anterior sigue activa.
- test_failed_verification_of_new_corpus_keeps_older_generation (caso 7 del punto 4.1 de la spec): si falla la verificación de un corpus nuevo no se borra la generación anterior.
- test_keyboard_interrupt_while_writing_is_raised_again (aceptación MUST NOT 1): un KeyboardInterrupt durante la escritura se vuelve a lanzar.
- test_keyboard_interrupt_while_writing_keeps_store_unchanged (aceptación MUST NOT 1): tras ese KeyboardInterrupt se elimina v_writing y ACTIVE no cambia.
- test_keyboard_interrupt_on_final_rename_leaves_no_new_folder (aceptación MUST NOT 1): un Ctrl+C al renombrar v_writing no deja carpeta nueva y ACTIVE no cambia.
- test_keyboard_interrupt_on_pointer_move_keeps_old_generation (salidas: StoreKeeper.save_version): un Ctrl+C al mover ACTIVE conserva activa y presente la generación anterior.
- test_write_error_raises_os_error_and_keeps_store_unchanged (salidas: StoreKeeper.save_version): un disco lleno lanza OSError y deja el almacén idéntico.
- test_pointer_move_error_raises_os_error_and_keeps_pointer (salidas: StoreKeeper.save_version): un OSError al mover ACTIVE se propaga y ACTIVE sigue en la versión anterior.
- test_read_only_processed_folder_raises_os_error (salidas: StoreKeeper.save_version): una carpeta processed de solo lectura lanza OSError y ACTIVE no cambia.

### test_load_version.py
- test_store_keeper_is_created_without_arguments (salidas: clase StoreKeeper): StoreKeeper se crea sin argumentos.
- test_missing_processed_folder_gives_no_index (aceptación MUST 3): sin carpeta processed devuelve LoadVersionOutput con data y failure None.
- test_folder_without_pointer_gives_no_index (aceptación MUST 3): una carpeta sin ACTIVE devuelve data y failure None.
- test_returns_version_data_of_active_version (salidas: StoreKeeper.load_version): devuelve un VersionData con el nombre de la versión activa y sin failure.
- test_loaded_chunks_equal_saved_chunks (aceptación MUST 2): los chunks cargados son iguales a los guardados, con unicode, comillas y barras invertidas.
- test_loaded_chunks_keep_max_chunk_size_of_settings (aceptación MUST 2): cada Chunk cargado lleva el max_chunk_size de sus ajustes.
- test_empty_file_keeps_its_hash_with_no_chunks (aceptación MUST 2): un __init__.py vacío vuelve como (hash, []).
- test_loaded_bm25_equals_saved_bm25 (aceptación MUST 2): los datos BM25 cargados son iguales a los guardados.
- test_loaded_bm25_keywords_are_frozenset (salidas: StoreKeeper.load_version): las keywords cargadas son un frozenset.
- test_loaded_settings_equal_saved_settings (restricciones 7): los ajustes cargados guardan el nombre del modelo de embeddings.
- test_loaded_settings_keep_missing_model (aceptación MUST 2): embedding_model None (caso 15 del punto 4.1 de la spec) se conserva al cargar.
- test_vectors_none_before_add_vectors (aceptación MUST 2): vectors es None antes de add_vectors.
- test_second_load_returns_same_object (aceptación MUST 3): una segunda carga con ACTIVE igual devuelve el mismo objeto VersionData.
- test_second_load_does_not_read_version_files (aceptación MUST 3): la segunda carga no lee los archivos aunque estén dañados.
- test_new_store_keeps_no_version_in_memory (salidas: clase StoreKeeper): un StoreKeeper nuevo carga de disco un objeto distinto pero igual.
- test_loads_new_version_after_another_process_activates_it (punto 4.7 de la spec): carga la versión nueva cuando otro proceso cambia ACTIVE.
- test_damaged_chunks_file_gives_failure_without_raising (aceptación MUST 3): un chunks.json dañado (caso 14 del punto 4.1 de la spec) da failure sin lanzar.
- test_missing_settings_file_gives_failure (salidas: StoreKeeper.load_version): un settings.json ausente da failure.
- test_bm25_file_of_wrong_shape_gives_failure (salidas: StoreKeeper.load_version): un bm25.json JSON válido con forma incorrecta da failure.
- test_settings_file_with_size_above_limit_gives_failure (prohibiciones 2): un settings.json con max_chunk_size 3000 nunca se carga.
- test_damaged_vectors_file_gives_failure (salidas: StoreKeeper.load_version): un vectors.npy truncado da failure.
- test_pointer_to_deleted_version_gives_failure (salidas: StoreKeeper.load_version): ACTIVE apuntando a una carpeta borrada da failure.
- test_pointer_to_writing_folder_gives_failure (salidas: StoreKeeper.load_version): ACTIVE apuntando a v_writing da failure.
- test_pointer_outside_processed_folder_gives_failure (prohibiciones 3 / aceptación MUST NOT 3): ACTIVE con "../v1_120" da failure y no sale de la carpeta.
- test_unreadable_pointer_gives_failure (salidas: StoreKeeper.load_version): un ACTIVE sin permiso de lectura da failure.
- test_processed_dir_that_is_a_file_does_not_raise (salidas: StoreKeeper.load_version): pasar un archivo como carpeta processed no lanza y da data None.
- test_failure_returns_version_kept_in_memory (aceptación MUST 3): con failure devuelve la versión anterior guardada en memoria.
- test_failed_version_not_read_again_while_pointer_names_it (aceptación MUST 3): la versión fallida no se relee aunque se repare mientras ACTIVE la nombre.
- test_failed_version_read_again_after_pointer_names_another (aceptación MUST 3): tras activar otra versión, la fallida reparada se vuelve a leer.
- test_memory_is_kept_per_processed_folder (salidas: clase StoreKeeper): la copia en memoria se guarda por carpeta processed.
- test_failure_in_one_folder_does_not_touch_other_folder (salidas: clase StoreKeeper): un fallo en una carpeta no afecta a la otra.
- test_vectors_added_later_reach_the_memory_copy (aceptación MUST 2): los vectores añadidos en segundo plano (caso 17 del punto 4.1 de la spec) llegan a la copia en memoria.
- test_loaded_vectors_keep_float32_windows (restricciones 7): un chunk con 3 ventanas vuelve como matriz float32 de (3, 384).
- test_loaded_vectors_accepted_as_old_vectors_by_embed_index_input (aceptación MUST 2 / descripciones 2): los vectores cargados entran como old_vectors de EmbedIndexInput sin conversión.
- test_round_trip_at_vllm_corpus_scale (descripciones 1): 4000 chunks con BM25 y embeddings se guardan y se recargan iguales.

### test_active_version.py
- test_missing_processed_folder_gives_none (aceptación MUST 3): sin carpeta processed devuelve ActiveVersionOutput con version None.
- test_folder_without_pointer_gives_none (aceptación MUST 3): sin ACTIVE devuelve None.
- test_gives_name_written_by_save_version (salidas: StoreKeeper.active_version): devuelve el nombre que escribió save_version.
- test_follows_activation_made_by_another_process (salidas: StoreKeeper.active_version): lee ACTIVE en cada llamada y sigue los cambios de otro proceso.
- test_gives_name_even_when_version_is_damaged (salidas: StoreKeeper.active_version): devuelve el nombre aunque la versión esté dañada.
- test_unreadable_pointer_raises_os_error (salidas: StoreKeeper.active_version): un ACTIVE sin permiso de lectura lanza OSError.

### test_add_vectors.py
- test_returns_add_vectors_output_with_version (salidas: StoreKeeper.add_vectors): devuelve AddVectorsOutput con el nombre de la versión.
- test_makes_vectors_file_visible_without_temp_file (aceptación MUST 4): deja vectors.npy visible y sin vectors.npy.tmp.
- test_vectors_file_is_moved_with_os_replace (aceptación MUST 4): si falla el os.replace, vectors.npy no aparece.
- test_keyboard_interrupt_leaves_version_lexical_only (restricciones 11): un Ctrl+C en el proceso de segundo plano deja la versión solo léxica.
- test_missing_version_raises_file_not_found (aceptación MUST 4): una versión inexistente lanza FileNotFoundError.
- test_version_deleted_by_new_generation_raises_file_not_found (caso 17 del punto 4.1 de la spec): vectores para una versión ya borrada por una generación nueva lanzan FileNotFoundError.
- test_writing_folder_name_raises_file_not_found (salidas: StoreKeeper.add_vectors): el nombre v_writing lanza FileNotFoundError y no escribe en ella.
- test_version_outside_processed_folder_raises_file_not_found (prohibiciones 3 / aceptación MUST NOT 3): "../v1_120" lanza FileNotFoundError y no escribe fuera.
- test_missing_chunk_vector_raises_value_error (aceptación MUST 4): un chunk sin matriz lanza ValueError y no escribe vectors.npy.
- test_missing_file_entry_raises_value_error (aceptación MUST 4): un archivo entero sin vectores lanza ValueError y no escribe vectors.npy.
- test_extra_chunk_vector_raises_value_error (salidas: StoreKeeper.add_vectors): un id de chunk sobrante lanza ValueError y no escribe vectors.npy.
- test_vectors_of_another_chunk_size_raise_value_error (aceptación MUST 4): los vectores de v1_80 no entran en v1_120.
- test_failed_add_keeps_previous_vectors (aceptación MUST 4): un ValueError conserva los vectores anteriores.
- test_second_add_replaces_vectors (aceptación MUST 4): una segunda llamada reemplaza los vectores.
- test_read_only_version_folder_raises_os_error (salidas: StoreKeeper.add_vectors): una carpeta de versión de solo lectura lanza OSError sin escribir vectors.npy.
- test_reactivated_version_keeps_its_vectors (aceptación MUST 1 a): reactivar una versión conserva sus vectores.
- test_version_with_new_settings_starts_without_vectors (caso 17 del punto 4.1 de la spec): una versión nueva empieza sin vectores.
- test_add_vectors_input_rejects_float64_matrix (aceptación MUST 4): una matriz float64 lanza ValidationError.
- test_add_vectors_input_rejects_wrong_shape (aceptación MUST 4): las formas (0, 384), (1, 383), (384,) y (1, 1, 384) lanzan ValidationError.
- test_add_vectors_input_rejects_list_of_floats (salidas: AddVectorsInput): una lista de floats en lugar de matriz lanza ValidationError.
- test_add_vectors_input_requires_version (salidas: AddVectorsInput): sin version lanza ValidationError.

### test_models_and_constants.py
- test_save_version_input_rejects_bm25_as_dict (salidas: SaveVersionInput): bm25 como dict lanza ValidationError.
- test_save_version_input_rejects_bm25_as_plain_tuple (salidas: SaveVersionInput): bm25 como tupla simple lanza ValidationError.
- test_save_version_input_rejects_path_object (restricciones 5): processed_dir como Path lanza ValidationError.
- test_save_version_input_requires_settings (salidas: SaveVersionInput): sin settings lanza ValidationError.
- test_load_version_input_rejects_non_str_folder (salidas: LoadVersionInput): processed_dir None, Path o bytes lanza ValidationError.
- test_load_version_input_has_no_default_folder (salidas: LoadVersionInput): sin processed_dir lanza ValidationError.
- test_active_version_input_rejects_non_str_folder (salidas: ActiveVersionInput): processed_dir None, Path o bytes lanza ValidationError.
- test_active_version_input_has_no_default_folder (salidas: ActiveVersionInput): sin processed_dir lanza ValidationError.
- test_store_file_name_constant (salidas: constantes de src.shared.defaults): cada nombre de archivo del almacén tiene su valor fijado.
- test_version_name_matches_final_names (salidas: VERSION_NAME): acepta v1_120, v11_2000 y v2_1 y captura sus dos números.
- test_version_name_rejects_other_names (salidas: VERSION_NAME): rechaza v_writing, ACTIVE, v1_ y v_120.
- test_store_read_errors_cover_damaged_files (salidas: STORE_READ_ERRORS): contiene exactamente los errores de archivo ausente o dañado.

### test_isolation.py
- test_imports_only_standard_library_numpy_pydantic_and_shared (aceptación MUST NOT 2): el módulo solo importa biblioteca estándar, numpy, pydantic y src.shared.
- test_full_flow_uses_only_the_processed_folder (aceptación MUST NOT 3 / prohibiciones 3): el flujo completo no toca ninguna ruta fuera de la carpeta processed.
- test_full_flow_prints_nothing (aceptación MUST NOT 4): el flujo completo, fallos incluidos, no escribe nada en stdout ni stderr.
- test_full_flow_leaves_no_file_open (restricciones 16): el flujo completo no deja archivos abiertos (ningún ResourceWarning).
- test_load_never_raises_on_any_damaged_file (aceptación MUST NOT 4 / prohibiciones 5): dañar cualquiera de los cuatro archivos de la versión da failure sin lanzar.
