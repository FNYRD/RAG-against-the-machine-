# chunking
## Probado
### test_chunk_input.py
- test_accepts_a_path_that_does_not_exist (acceptance MUST 1): una ruta que no existe no lanza ValidationError al crear ChunkInput.
- test_accepts_a_folder_path (acceptance MUST 1): una ruta que es una carpeta no lanza ValidationError al crear ChunkInput.
- test_accepts_max_chunk_size_at_each_limit (acceptance MUST 1): max_chunk_size 1 y 2000 se aceptan.
- test_rejects_max_chunk_size_out_of_range (acceptance MUST 1, prohibitions 2): max_chunk_size 0, 2001, -1 y 3000 lanzan ValidationError.
- test_rejects_max_chunk_size_of_another_type (acceptance MUST 1): max_chunk_size "500", 500.0, True y None lanzan ValidationError sin convertirse.
- test_rejects_paths_as_a_single_string (acceptance MUST 1): paths como un str suelto en vez de lista lanza ValidationError.
- test_rejects_paths_as_a_tuple (acceptance MUST 1): paths como tupla lanza ValidationError sin convertirse a lista.
- test_rejects_pathlib_paths_in_the_list (acceptance MUST 1): una lista de objetos Path lanza ValidationError.
- test_rejects_old_index_none (acceptance MUST 1): old_index None lanza ValidationError.
- test_rejects_old_index_entry_as_a_list (acceptance MUST 1): una entrada de old_index como lista [hash, chunks] lanza ValidationError sin convertirse a tupla.

### test_new_index.py
- test_returns_a_chunking_output (outputs: Chunking.chunking): el resultado es un ChunkingOutput.
- test_output_fields_are_new_index_new_added_and_logs (outputs: ChunkingOutput): es una NamedTuple con los campos new_index, new_added y logs en ese orden.
- test_empty_path_list_gives_three_empty_dicts (outputs: Chunking.chunking): sin rutas devuelve tres dicts vacíos.
- test_hash_is_the_content_hash_of_the_file_bytes (acceptance MUST 2): el hash guardado es content_hash de los bytes del archivo.
- test_hash_is_64_lowercase_hex_sha256 (acceptance MUST 2, constraints 11): el hash es el sha256 en 64 caracteres hexadecimales en minúscula.
- test_new_file_gets_the_chunks_of_the_chunker_machine (acceptance MUST 2, constraints 10): un archivo nuevo .py, .md, .txt o CMakeLists.txt recibe su hash y los chunks que da ChunkerMachine.chunk_text.
- test_new_file_is_in_new_added_with_the_same_value (acceptance MUST 2): un archivo nuevo de cada tipo está en new_added con el mismo valor que en new_index.
- test_indexes_py_md_and_txt_in_one_call (descriptions 1): una sola llamada indexa archivos .py, .md y .txt sin entradas en logs.
- test_whitespace_only_file_is_indexed_with_no_chunks (acceptance MUST 2 y 3): un archivo solo con espacios y saltos de línea está en new_index con su hash y la lista de chunks vacía.
- test_max_chunk_size_one_matches_the_chunker (acceptance MUST 2): con max_chunk_size 1 los chunks son los del chunker.
- test_relative_path_is_kept_as_given_key (prohibitions 3): una ruta relativa se usa tal cual como clave y como ruta de los chunks.

### test_incremental.py
- test_unchanged_file_keeps_exactly_the_old_chunks (acceptance MUST 2, descriptions 2): con el mismo hash, new_index guarda exactamente los chunks viejos.
- test_unchanged_file_is_not_in_new_added (acceptance MUST 2): una ruta con el mismo hash no está en new_added.
- test_changed_file_is_chunked_again (acceptance MUST 2): con un hash distinto, la ruta recibe el nuevo hash y los chunks del texto nuevo.
- test_changed_file_is_in_new_added (acceptance MUST 2): una ruta cambiada está en new_added con el mismo valor que en new_index.
- test_same_content_under_a_new_path_is_chunked_for_that_path (acceptance MUST 2): el mismo contenido en otra ruta se trocea para esa ruta y solo esa ruta está en new_added.
- test_old_path_missing_from_paths_is_dropped (acceptance MUST 5): una ruta de old_index que no está en paths no aparece en new_index ni en new_added.
- test_old_path_now_empty_is_in_no_output (acceptance MUST 3): un archivo indexado antes y vaciado ahora no aparece en ningún campo.
- test_old_path_now_deleted_is_only_in_logs (acceptance MUST 4): un archivo indexado antes y borrado ahora solo aparece en logs con "not found".
- test_second_run_with_the_previous_index_adds_nothing (acceptance MUST 2, descriptions 2): reindexar sin cambios con el índice anterior da el mismo new_index, new_added vacío y logs vacío.
- test_second_run_after_editing_one_file_adds_only_that_file (acceptance MUST 2, descriptions 2): tras editar un archivo, solo ese archivo está en new_added.
- test_same_instance_keeps_no_state_between_calls (outputs: Chunking.chunking): una segunda llamada sobre la misma instancia no arrastra rutas de la primera.

### test_skipped_files.py
- test_empty_file_is_in_no_output (acceptance MUST 3): un archivo de 0 bytes no aparece en new_index, new_added ni logs.
- test_missing_file_is_logged_as_not_found (acceptance MUST 4): una ruta que no existe queda en logs con "not found".
- test_folder_path_is_logged_as_not_found (acceptance MUST 4): una carpeta con nombre acabado en .md queda en logs con "not found".
- test_broken_symlink_is_logged_as_not_found (acceptance MUST 4): un enlace a un archivo borrado queda en logs con "not found".
- test_unreadable_file_is_logged_as_no_permission (acceptance MUST 4): un archivo sin permiso de lectura queda en logs con "no permission".
- test_disk_read_error_is_logged_as_damaged_file (acceptance MUST 4): un OSError con errno EIO al leer queda en logs con "damaged file".
- test_latin1_file_is_logged_as_not_utf8 (acceptance MUST 4): un texto en Latin-1 con acento queda en logs con "not UTF-8".
- test_truncated_multibyte_character_is_logged_as_not_utf8 (acceptance MUST 4): un archivo cortado a mitad de un carácter UTF-8 queda en logs con "not UTF-8".
- test_encoded_surrogate_is_logged_as_not_utf8 (acceptance MUST 4): los bytes de un surrogate suelto quedan en logs con "not UTF-8".
- test_utf16_file_is_logged_as_not_utf8 (acceptance MUST 4): un .txt en UTF-16 con BOM queda en logs con "not UTF-8".
- test_skipped_files_are_not_in_new_index_or_new_added (acceptance MUST 4): los archivos omitidos por cada razón no aparecen en new_index ni en new_added.
- test_valid_files_after_skipped_ones_are_still_processed (acceptance MUST 4): en un lote mezclado cada archivo malo queda en logs con su razón y los válidos se indexan.

### test_raw_text.py
- test_crlf_markdown_matches_the_chunker_on_the_raw_text (acceptance MUST 5): un .md con \r\n recibe los chunks del chunker sobre el texto sin cambiar los finales de línea.
- test_crlf_chunk_positions_match_the_raw_file (acceptance MUST 5): con \r\n el texto de cada chunk es su trozo del archivo original.
- test_mixed_line_ends_match_the_chunker_on_the_raw_text (acceptance MUST 5): un .txt con \r, \n y \r\n recibe los chunks del chunker sobre el texto sin cambiar.
- test_multibyte_positions_count_characters_not_bytes (acceptance MUST 5): con acentos, rayas y emoji el texto de cada chunk es su trozo del archivo contado en caracteres.

### test_errors_and_side_effects.py
- test_writes_nothing_to_stdout_or_stderr (acceptance MUST NOT 1): un lote con archivos válidos y omitidos no escribe nada en stdout ni stderr.
- test_writes_no_file (acceptance MUST NOT 1): la llamada no crea ni cambia ningún archivo o carpeta, logs incluidos.
- test_memory_error_while_reading_stops_the_call (acceptance MUST NOT 2): un MemoryError al leer llega al llamador sin cambios.
- test_other_os_error_while_reading_stops_the_call (acceptance MUST NOT 2): un OSError que no es EIO llega al llamador sin cambios y no va a logs.
- test_error_on_a_later_file_stops_the_whole_call (acceptance MUST NOT 2): un error en un archivo posterior a otro válido detiene la llamada.
- test_ctrl_c_while_reading_stops_the_call (acceptance MUST NOT 2): un KeyboardInterrupt al leer no se captura.
- test_leaves_no_file_open (constraints 16): ningún archivo queda abierto, tampoco los omitidos.

### test_volume.py
- test_large_markdown_at_size_2000_matches_the_chunker (acceptance MUST 2): un .md de unos 150 KB con párrafos de 2000, 2001 y 2600 caracteres recibe los chunks del chunker con max_chunk_size 2000.
- test_large_python_file_at_size_2000_matches_the_chunker (acceptance MUST 2): un .py de unos 150 KB con un literal de más de 2000 caracteres recibe los chunks del chunker con max_chunk_size 2000.
- test_no_chunk_is_wider_than_2000_characters (prohibitions 2): ningún chunk guardado abarca más de 2000 caracteres.
