# cli

## Probado

### test_help_and_usage.py
- test_help_lists_only_the_six_commands (acceptance MUST 1; constraints 4; outputs: _embed oculto): la ayuda de `python -m src` lista exactamente index, search, search_dataset, answer, answer_dataset y evaluate, sin _embed.
- test_each_command_answers_to_help (constraints 4): cada uno de los seis comandos responde a `--help` con código 0.
- test_usage_error_exits_two (acceptance MUST 4): un error de uso de Fire (comando mal escrito, falta k, falta la pregunta, opción desconocida, falta una ruta obligatoria, _embed incompleto) sale con 2.
- test_usage_error_runs_nothing (outputs: main()): ante un error de uso no se llama a ningún servicio ni se crea nada en disco.

### test_arguments.py
- test_search_query_arrives_as_typed (acceptance MUST 1; descriptions 3): "vllm, ray", "123" y "a#b" llegan a search como str tal cual se escribieron.
- test_answer_query_arrives_as_typed (acceptance MUST 1; descriptions 3): las mismas preguntas llegan a answer como str tal cual.
- test_search_unicode_query_arrives_as_typed (acceptance MUST 1; descriptions 3): una pregunta con caracteres no ASCII llega sin cambios.
- test_search_processed_dir_arrives_as_typed (acceptance MUST 1): un --processed_dir con forma de tupla llega como str.
- test_search_save_directory_arrives_as_typed (acceptance MUST 1 y 3): el fichero de search se escribe en la carpeta con el nombre exacto tecleado.
- test_search_dataset_paths_arrive_as_typed (acceptance MUST 1): dataset_path, save_directory y processed_dir llegan tal cual a search_dataset.
- test_answer_dataset_paths_arrive_as_typed (acceptance MUST 1): la ruta de resultados y la carpeta de guardado llegan tal cual a answer_dataset.
- test_evaluate_paths_arrive_as_typed (acceptance MUST 1): las tres rutas de evaluate llegan tal cual.
- test_index_paths_arrive_as_typed (acceptance MUST 1): raw_dir, processed_dir y log_dir llegan tal cual a index.
- test_embed_arguments_arrive_as_typed (acceptance MUST 5): una versión numérica y una carpeta rara llegan a run_background como str.
- test_log_dir_arrives_as_typed (acceptance MUST 1): el log de ejecución se escribe en el --log_dir tecleado.
- test_number_arguments_arrive_as_int (outputs: Cli): k y max_chunk_size llegan como int.
- test_unwritten_arguments_get_block_1_defaults (acceptance MUST 1): cada argumento no escrito recibe su valor por defecto del bloque 1.
- test_search_default_save_directory (acceptance MUST 3): sin --save_directory, search escribe en data/output/search_results/search.
- test_default_log_dir_is_logs (acceptance MUST 1 y 4): sin --log_dir, el log de ejecución de cada comando va a logs.
- test_log_dir_reaches_one_run_log_per_run (acceptance MUST 1): cada comando crea un único RunLog con su --log_dir y su nombre.
- test_embed_log_folder_reaches_one_run_log (outputs: _embed): _embed crea un único RunLog "embed" en la carpeta recibida.
- test_search_method_reaches_service (descriptions 2): los métodos semantic e hybrid llegan al servicio de búsqueda.
- test_missing_paths_are_left_to_the_service (acceptance MUST NOT 3): las rutas inexistentes llegan al servicio sin que la cli las compruebe.
- test_given_paths_leave_working_folder_untouched (prohibitions 3): con todas las rutas dadas, no se crea nada en la carpeta de trabajo, con éxito o con error.

### test_search_command.py
- test_search_stdout_is_only_the_confirmation (acceptance MUST 2): stdout es una sola línea con la ruta del fichero escrito.
- test_search_exits_zero (acceptance MUST 4): una búsqueda que escribe su fichero sale con 0.
- test_search_file_is_valid_student_search_results (constraints 5): el JSON escrito valida como StudentSearchResults.
- test_search_file_holds_question_sources_and_k (acceptance MUST 3): el fichero tiene un resultado con la pregunta, las fuentes del servicio y k.
- test_search_result_has_only_its_three_fields (outputs: search): cada resultado tiene solo question_id, question y retrieved_sources.
- test_search_gives_a_new_question_id_each_run (acceptance MUST 3): cada ejecución crea un question_id nuevo y no vacío.
- test_search_k_zero_writes_empty_sources (outputs: bloque 14 search): con k = 0 el fichero guarda k 0 y fuentes vacías.
- test_search_keeps_k_above_found_sources (outputs: bloque 14 search): con k mayor que las fuentes encontradas se guarda k y las fuentes halladas.
- test_search_file_name_has_date_and_time (acceptance MUST 3): el fichero se llama search_<YYYY-MM-DD>_<HH-MM-SS>.json con la hora actual.
- test_search_takes_suffix_2_when_name_is_taken (acceptance MUST 3): si el nombre está ocupado se usa _2.
- test_search_takes_suffix_3_when_2_is_taken (acceptance MUST 3): si el nombre y su _2 están ocupados se usa _3.
- test_search_never_overwrites_an_existing_file (acceptance MUST 3): los ficheros ya existentes conservan su contenido.
- test_two_searches_in_a_row_write_two_files (acceptance MUST 3): dos búsquedas seguidas escriben dos ficheros distintos.
- test_search_creates_missing_nested_save_directory (acceptance MUST 3): se crea un --save_directory anidado inexistente.
- test_search_writes_its_file_only_in_save_directory (acceptance MUST 3): el único JSON escrito está en la carpeta de guardado.
- test_search_activates_its_file_with_os_replace (acceptance MUST 3): el fichero se escribe aparte y se activa con os.replace.
- test_save_directory_that_is_a_file_fails_before_searching (acceptance MUST 3): una ruta de guardado que es un fichero da error con 1 antes de buscar.
- test_read_only_save_directory_fails_before_searching (acceptance MUST 3): una carpeta sin permiso de escritura da error con 1 antes de buscar.
- test_unwritable_save_directory_is_one_error_line (acceptance MUST 4): el error de la carpeta es una sola línea "error: " en stderr.
- test_failed_search_leaves_no_file (acceptance MUST NOT 2): sin índice, sin término, sin parte semántica o con Ctrl+C no queda ningún fichero.
- test_rejected_k_leaves_no_file (acceptance MUST NOT 2): un k rechazado por SearchInput no deja ningún fichero.
- test_failure_while_activating_leaves_no_partial_file (acceptance MUST NOT 2): disco lleno o Ctrl+C en os.replace no deja fichero entero ni parcial.
- test_failure_while_activating_exits_one (acceptance MUST 4): disco lleno o Ctrl+C al escribir sale con 1.
- test_failed_search_keeps_earlier_file (acceptance MUST 3 y MUST NOT 2): un fallo posterior mantiene intacto el fichero anterior y no añade otro.

### test_command_outputs.py
- test_success_exits_zero (acceptance MUST 4; outputs: main()): cada comando sale con 0 cuando tiene éxito.
- test_index_stdout_is_the_final_message (acceptance MUST 2; outputs: index): stdout de index es exactamente su mensaje final.
- test_index_up_to_date_stdout (outputs: index): un corpus sin cambios imprime "index already up to date: V".
- test_index_warnings_stay_out_of_stdout (acceptance MUST 2): con avisos, stdout sigue siendo solo el mensaje final.
- test_index_warnings_go_to_stderr (acceptance MUST 2): non_permission_dir, skipped y load_failure aparecen en stderr.
- test_index_warnings_go_to_run_log (acceptance MUST 2): los tres tipos de aviso llegan al log de ejecución.
- test_search_dataset_stdout_is_the_summary (acceptance MUST 2; outputs: search_dataset): stdout son las dos líneas de resumen con la ruta.
- test_answer_stdout_is_one_json_line (acceptance MUST 2; outputs: answer): el MinimalAnswer se imprime en una sola línea.
- test_answer_stdout_is_the_service_answer (constraints 5; descriptions 1): stdout valida como MinimalAnswer y es igual al del servicio.
- test_answer_with_line_breaks_stays_one_line (outputs: answer): una respuesta con saltos de línea y código sigue en una sola línea.
- test_answer_empty_answer_is_printed (outputs: bloque 15 answer): una respuesta vacía se imprime igualmente como JSON.
- test_answer_dataset_stdout_is_the_summary (acceptance MUST 2; outputs: answer_dataset): stdout son las dos líneas de resumen con la ruta.
- test_evaluate_stdout_is_recalls_and_report (acceptance MUST 2; outputs: evaluate): una línea Recall@N con tres decimales por N y luego el informe, sin explicaciones.
- test_evaluate_without_recalls_prints_only_report (outputs: evaluate): con k = 0 solo se imprime la línea del informe.
- test_evaluate_prints_zero_recall (outputs: evaluate): un recall de 0 se imprime como 0.000.

### test_errors.py
- test_service_error_exits_one (acceptance MUST 4): cada error de un servicio sale con 1.
- test_service_error_is_one_stderr_line (acceptance MUST 4; outputs: main()): cada error es una sola línea "error: <mensaje>" en stderr, también cuando el servicio ya lo registró.
- test_service_error_goes_to_run_log (acceptance MUST 4): el error es un único evento error en el log de ejecución.
- test_service_error_keeps_stdout_empty (acceptance MUST 2): un comando fallido no imprime nada en stdout.
- test_ctrl_c_exits_one (acceptance MUST 4): Ctrl+C durante cualquier comando sale con 1.
- test_ctrl_c_is_one_stderr_line (acceptance MUST 4; MUST NOT 1): Ctrl+C es una sola línea de error en stderr, sin traceback.
- test_ctrl_c_goes_to_run_log (acceptance MUST 4): Ctrl+C es un único evento error en el log de ejecución.
- test_bare_memory_error_is_a_clean_error_exit (acceptance MUST 4; constraints 16): un MemoryError sin mensaje sale con 1 y una sola línea de error.
- test_rejected_value_shows_only_spec_message (acceptance MUST 4; prohibitions 2): un valor rechazado por un modelo de entrada muestra solo el mensaje de la spec en stderr.
- test_rejected_value_logs_only_spec_message (acceptance MUST 4): el log de ejecución guarda solo el mensaje de la spec.
- test_rejected_value_exits_one (acceptance MUST 4; prohibitions 2): un valor rechazado (k negativo, k 0 en answer, max_chunk_size 0, 2001 o 3000) sale con 1.
- test_index_accepts_chunk_size_limits (prohibitions 2; outputs: index): max_chunk_size 1 y 2000 llegan al constructor del índice.
- test_malformed_value_exits_one (acceptance MUST 4; descriptions 3): tipo erróneo, pregunta en blanco o método desconocido salen con 1.
- test_malformed_value_is_one_clean_line (acceptance MUST 4; MUST NOT 1): esos casos son una sola línea, sin volcado de pydantic ni traceback.

### test_embed_command.py
- test_embed_calls_run_background_with_its_version (acceptance MUST 5): _embed pasa la carpeta y la versión a run_background.
- test_embed_prints_nothing_on_success (outputs: _embed): con éxito no imprime nada en stdout ni en stderr.
- test_embed_exits_zero_on_success (acceptance MUST 4): _embed sale con 0 cuando añade los vectores.
- test_embed_on_version_with_vectors_exits_zero (outputs: bloque 8 run_background): una versión que ya tiene vectores es un éxito con 0.
- test_embed_failure_exits_one (acceptance MUST 5): cada fallo de run_background sale con 1.
- test_embed_failure_writes_embed_run_log (acceptance MUST 5; outputs: _embed): el fallo se escribe en embed_<fecha>_<hora>.jsonl de la carpeta recibida.
- test_embed_failure_is_an_error_event (acceptance MUST 5): ese log guarda el fallo como un único evento error.
- test_embed_interrupted_exits_one (acceptance MUST 4 y 5): una interrupción de _embed sale con 1.

### test_end_to_end.py
- test_index_end_to_end_exits_zero (acceptance MUST 4; constraints 14): index real con todos los valores por defecto sale con 0.
- test_index_end_to_end_prints_only_final_message (acceptance MUST 2): stdout de index real es solo su mensaje final.
- test_index_again_reports_up_to_date (outputs: index): reindexar el mismo corpus imprime la línea de índice al día con la misma versión.
- test_search_end_to_end_writes_valid_file (acceptance MUST 3; constraints 5 y 14): search real escribe un StudentSearchResults válido en la carpeta por defecto.
- test_search_end_to_end_keeps_question_and_k (acceptance MUST 3): el fichero real guarda la pregunta tecleada y k.
- test_search_end_to_end_keeps_comma_query (acceptance MUST 1; descriptions 3): "vllm, ray" tecleado en la shell es la pregunta del fichero.
- test_search_end_to_end_unmatched_query_is_one_error_line (acceptance MUST 4): una pregunta sin términos indexados es una sola línea de error.
- test_search_end_to_end_unmatched_query_leaves_no_file (acceptance MUST NOT 2): esa búsqueda fallida no añade ningún fichero.
- test_search_without_index_is_one_error_line (acceptance MUST 4): search sin índice sale con 1 y "error: run index first".
- test_search_dataset_end_to_end_prints_summary (acceptance MUST 2): search_dataset real imprime el número de preguntas y la ruta.
- test_evaluate_end_to_end_prints_recalls_and_report (acceptance MUST 2): evaluate real tras search_dataset imprime Recall@1, Recall@3 y un informe que existe.
- test_evaluate_missing_file_is_one_error_line (acceptance MUST 4): el error real de evaluate no se imprime dos veces.
- test_evaluate_missing_file_is_one_error_event (acceptance MUST 4): el log de ejecución guarda ese error una sola vez.
- test_index_end_to_end_rejects_chunk_size_3000 (prohibitions 2): index real con --max_chunk_size 3000 sale con 1 y el mensaje de la spec.
- test_index_end_to_end_without_raw_folder (acceptance MUST 4): index real sin data/raw es una sola línea de error.
- test_embed_entry_without_vectors_exits_one (acceptance MUST 5): la entrada real de _embed sin vectores en su entrada estándar sale con 1.
- test_embed_entry_without_vectors_writes_embed_run_log (acceptance MUST 5): ese fallo queda en embed_<fecha>_<hora>.jsonl.
- test_no_traceback_with_odd_input (acceptance MUST NOT 1; prohibitions 5; descriptions 3): ninguna entrada rara de un evaluador imprime un traceback.
- test_odd_input_exits_nonzero (acceptance MUST 4; prohibitions 5): cada entrada rara termina con 1 o 2.
- test_ctrl_c_while_libraries_load_exits_one (acceptance MUST 4): Ctrl+C mientras cargan las librerías, antes de leer el comando, sale con 1.
- test_ctrl_c_while_libraries_load_goes_only_to_stderr (acceptance MUST 4): ese Ctrl+C es una línea de error en stderr y no crea log de ejecución.

### test_code_rules.py
- test_cli_file_is_src_main (outputs: Cli): la clase Cli está en src/__main__.py.
- test_cli_passes_flake8 (constraints 2): flake8 no encuentra nada en src/__main__.py.
- test_cli_passes_mypy_with_subject_flags (constraints 2): mypy con los flags del subject pasa en el fichero de la cli.
- test_every_function_and_class_has_a_docstring (constraints 2): el módulo, cada función y cada clase tienen docstring.
- test_cli_imports_only_the_service_layer (constraints 12): la cli no importa retrievers, chunkers, embedder ni generador.
- test_cli_names_no_concrete_retriever (constraints 9): la cli no nombra ninguna clase concreta de retriever.
- test_cli_never_imports_the_moulinette (prohibitions 1): la cli no importa ni llama a la moulinette.
- test_cli_opens_files_only_inside_with (constraints 16): cada open() de la cli está dentro de un with.

## TESTS:
### 1. Un archivo se abre sin `with`
- Línea que lo rompe: src/__main__.py:463 → `os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())`
- Causa: `os.open` abre `os.devnull` fuera de un `with`, y nadie lo cierra.
- Pruebas que fallan:
  - test_cli_opens_files_only_inside_with (constraints 16): hay un archivo abierto sin gestor de contexto. La prueba lee el código de `src/__main__.py` → `assert [463] == []`

Resuelto: todas las pruebas pasan (2026-12-12).
