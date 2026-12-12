# logs
## Probado
### test_run_log.py
- test_input_accepts_each_log_type (acceptance MUST 1): RunLogInput acepta cada uno de los tipos warning, error, info y final.
- test_log_types_constant_holds_exactly_the_four_types (outputs: src.shared.defaults): LOG_TYPES tiene exactamente los cuatro tipos y LOG_FINAL_TYPE es "final".
- test_input_rejects_unknown_type (acceptance MUST 1): un tipo fuera de los cuatro ("debug", "Warning", "ERROR", "", "final ", "critical") lanza ValidationError.
- test_input_rejects_non_str_message (acceptance MUST 1, constraints 5): un mensaje bytes, int, None o float lanza ValidationError sin convertirse.
- test_input_rejects_non_str_question_id (outputs: RunLogInput): un question_id int, bytes o lista lanza ValidationError.
- test_input_rejects_non_str_type (outputs: RunLogInput): un tipo que no es str lanza ValidationError.
- test_input_question_id_defaults_to_none (outputs: RunLogInput): sin question_id el valor es None.
- test_rejected_input_writes_nothing_between_valid_events (acceptance MUST 1): un evento rechazado entre dos válidos no añade línea al fichero.
- test_rejected_first_input_creates_no_folder (acceptance MUST 1, MUST NOT 2): un primer evento rechazado no crea carpeta y run_file sigue en NO_LOG_FILE.
- test_first_record_creates_log_folder (acceptance MUST 2): el primer evento crea la carpeta de logs.
- test_first_record_creates_nested_log_folder (acceptance MUST 2, prohibitions 3): una carpeta de logs con padres inexistentes se crea entera y el fichero queda dentro.
- test_file_name_follows_command_date_time_pattern (acceptance MUST 2, constraints 4): para cada comando del CLI el fichero se llama <command>_<YYYY-MM-DD>_<HH-MM-SS>.jsonl con la hora del registro.
- test_file_name_constants (outputs: src.shared.defaults): LOG_FILE_SUFFIX es ".jsonl", LOG_TIME_FORMAT es "%Y-%m-%d_%H-%M-%S" y NO_LOG_FILE es "no file".
- test_file_name_time_is_taken_at_first_record_not_at_init (acceptance MUST 2): la hora del nombre es la del primer evento, no la de crear el RunLog.
- test_later_events_go_to_the_same_file_across_seconds (acceptance MUST 2): eventos de segundos posteriores van al mismo fichero y no aparece un segundo fichero.
- test_existing_log_folder_with_earlier_run_is_reused (acceptance MUST 2, MUST NOT 4): en una carpeta con el fichero de una ejecución anterior se crea uno nuevo y el antiguo queda intacto.
- test_log_dir_with_trailing_slash (prohibitions 3): una carpeta de logs escrita con barra final se usa como esa carpeta.
- test_file_is_written_only_inside_given_folder (prohibitions 3): el fichero va a la carpeta del argumento y no se crea nada en el directorio de trabajo.
- test_default_log_dir_is_relative_to_working_directory (outputs del bloque 1): DEFAULT_LOG_DIR es "logs" y el fichero se crea bajo él en el directorio de trabajo.
- test_each_event_adds_one_json_line_with_its_fields (acceptance MUST 3): cada evento añade una línea JSON con exactamente time, type, message y question_id.
- test_question_id_none_is_null_in_file (acceptance MUST 3): un question_id ausente se escribe como null.
- test_time_field_uses_log_time_format (acceptance MUST 3): el campo time sigue LOG_TIME_FORMAT y es la hora del registro.
- test_n_events_of_every_type_give_n_whole_lines_in_order (acceptance MUST 3): 200 eventos de todos los tipos dan 200 líneas enteras en orden de registro.
- test_multiline_message_stays_one_line (acceptance MUST 3, descriptions 3): un mensaje con saltos de línea, como el texto de un ValidationError, ocupa una sola línea.
- test_non_ascii_message_round_trips (acceptance MUST 3, descriptions 3): un mensaje y un question_id con acentos y símbolos se guardan exactos.
- test_message_with_undecodable_file_name_is_recorded (acceptance MUST 3, prohibitions 5, descriptions 3): un aviso con un nombre de fichero no UTF-8 (surrogate suelto) se escribe como línea entera sin lanzar.
- test_empty_message_is_recorded (acceptance MUST 3): un mensaje y un question_id vacíos añaden una línea entera.
- test_message_holding_a_full_chunk_is_recorded (acceptance MUST 3, prohibitions 2): un mensaje con un chunk de código de 2000 caracteres es una línea entera.
- test_concurrent_records_give_whole_lines (acceptance MUST 3): 8 hilos con 100 eventos cada uno dan 800 líneas enteras, cada evento una vez y en el orden de su hilo.
- test_concurrent_first_events_create_a_single_file (acceptance MUST 2 y 3): 16 hilos que registran su primer evento a la vez crean una sola carpeta y un solo fichero con todos los eventos.
- test_half_written_line_is_removed_after_failed_write (acceptance MUST 3): una escritura cortada por disco lleno no deja línea a medias y el evento se escribe entero en la siguiente llamada.
- test_failed_first_write_leaves_no_partial_line (acceptance MUST 3, MUST NOT 1): si se corta la primera escritura, el reintento deja solo líneas enteras en orden.
- test_non_final_event_goes_to_stderr_with_type_prefix (acceptance MUST 4): warning, error e info se imprimen en stderr como '<type>: <message>'.
- test_stderr_line_ends_with_question_id (acceptance MUST 4): con question_id la línea de stderr termina en ' (question_id: <id>)'.
- test_empty_question_id_is_still_shown_on_stderr (acceptance MUST 4): un question_id vacío no es None y su sufijo se imprime.
- test_non_final_event_never_goes_to_stdout (acceptance MUST NOT 3): warning, error e info nunca llegan a stdout.
- test_final_event_goes_only_to_stdout_without_prefix (acceptance MUST 4, MUST NOT 3): final imprime solo su mensaje en stdout y nada en stderr.
- test_final_event_with_question_id_has_no_suffix_on_stdout (acceptance MUST 4): un final con question_id imprime solo su mensaje en stdout.
- test_record_returns_true_when_event_reaches_file (acceptance MUST 4, outputs: RunLog.record): record devuelve el bool True cuando el evento llega al fichero.
- test_run_file_is_no_file_before_first_event (acceptance MUST 5): antes de cualquier evento run_file devuelve NO_LOG_FILE.
- test_run_file_returns_existing_path_after_first_event (acceptance MUST 5): tras el primer evento run_file es la ruta del fichero que lo contiene.
- test_run_file_is_stable_over_repeated_calls (acceptance MUST 5): llamadas repetidas a run_file dan la misma ruta.
- test_run_file_is_no_file_while_folder_cannot_be_created (outputs: RunLog.run_file): run_file es NO_LOG_FILE si ningún evento pudo crear el fichero.
- test_record_does_not_raise_when_folder_is_a_file (acceptance MUST NOT 1, prohibitions 5): si la ruta de la carpeta es un fichero normal, record devuelve False sin lanzar.
- test_record_does_not_raise_when_parent_is_a_file (acceptance MUST NOT 1, prohibitions 5): si la carpeta cuelga de un fichero normal, record devuelve False sin lanzar.
- test_failed_event_still_goes_to_stderr (acceptance MUST NOT 1, MUST 4): un evento que no llegó al fichero se imprime igualmente en stderr.
- test_failure_notice_carries_a_cause (acceptance MUST NOT 1): el aviso de fallo sigue LOG_WRITE_FAILED_MESSAGE con una causa no vacía.
- test_failure_notice_cause_is_permission_denied_for_read_only_file (acceptance MUST NOT 1): con el fichero de solo lectura la causa del aviso es "Permission denied".
- test_kept_events_are_written_in_order_when_folder_frees (acceptance MUST NOT 1): los eventos guardados en memoria se escriben en su orden original antes del nuevo cuando la carpeta se libera.
- test_kept_events_are_written_in_order_after_file_turns_writable (acceptance MUST NOT 1, MUST NOT 4): un fallo a mitad de ejecución guarda los eventos y luego los escribe en orden tras las líneas anteriores, que no cambian.
- test_first_event_in_read_only_folder_is_kept_and_retried (acceptance MUST NOT 1, MUST 5): en una carpeta de solo lectura el primer evento da False y no hay fichero, y el reintento escribe todos los eventos.
- test_final_event_during_failure_stays_off_stderr (acceptance MUST NOT 3, MUST NOT 1): un final que no se puede escribir sale solo por stdout y stderr tiene solo el aviso de fallo.
- test_failure_notice_is_printed_once_over_many_failures (acceptance MUST NOT 5): cinco escrituras fallidas imprimen un solo aviso.
- test_failure_notice_not_repeated_after_recovery_and_new_failure (acceptance MUST NOT 5): fallar, recuperarse y volver a fallar imprime un solo aviso para el RunLog.
- test_each_run_log_prints_its_own_notice (acceptance MUST NOT 5): dos RunLog que fallan imprimen un aviso cada uno.
- test_init_creates_nothing (acceptance MUST NOT 2): RunLog.__init__ no crea carpeta ni fichero.
- test_run_file_creates_nothing (acceptance MUST NOT 2): RunLog.run_file no crea carpeta ni fichero.
- test_init_does_not_fail_on_unusable_log_dir (outputs: RunLog): RunLog.__init__ no falla ni toca el fichero que ocupa la ruta de la carpeta.
- test_earlier_bytes_stay_identical_after_each_event (acceptance MUST NOT 4): tras cada evento el contenido anterior es prefijo byte a byte del fichero y solo se suma una línea.
- test_earlier_bytes_stay_identical_after_retry_flush (acceptance MUST NOT 4): vaciar los eventos guardados tras una escritura cortada no reescribe lo que ya estaba en el fichero.
- test_records_leak_no_file_descriptors (constraints 16): registrar muchos eventos no aumenta los descriptores de fichero abiertos.
- test_failed_writes_leak_no_file_descriptors (constraints 16): las escrituras fallidas por disco lleno no dejan descriptores de fichero abiertos.
- test_second_run_in_same_second_gets_number_2 (acceptance MUST 2): un segundo RunLog del mismo comando cuyo primer evento cae en el mismo segundo recibe _2 antes del sufijo.
- test_four_runs_in_same_second_get_consecutive_numbers (acceptance MUST 2, constraints 4): cuatro ejecuciones de search_dataset en el mismo segundo reciben sin número, _2, _3 y _4, y no se crea nada más.
- test_interleaved_records_stay_in_each_run_file (acceptance MUST 2 y 3): dos ejecuciones del mismo comando en el mismo segundo que registran por turnos escriben cada evento solo en su fichero y en su orden.
- test_run_file_of_each_run_stays_its_own_after_interleaving (acceptance MUST 2 y 5): tras registros intercalados, run_file de cada ejecución sigue siendo la ruta de su primer evento y las dos son distintas.
- test_second_run_does_not_cut_or_change_first_file (acceptance MUST 2, MUST NOT 4): los primeros eventos de una segunda ejecución en el mismo segundo dejan el fichero de la primera igual byte a byte.
- test_existing_read_only_file_of_same_second_is_never_opened_for_writing (acceptance MUST 2): un fichero de solo lectura de otra ejecución de search en el mismo segundo no se abre para escribir: la nueva ejecución devuelve True en su fichero _2 y el antiguo conserva sus bytes.
- test_existing_files_with_and_without_number_give_number_3 (acceptance MUST 2): si ya existen el fichero sin número y el _2 de ese segundo, la nueva ejecución recibe _3 y ambos quedan intactos.
- test_file_of_longer_command_in_same_second_gives_no_number (acceptance MUST 2, constraints 4): un fichero de search_dataset del mismo segundo es de otro comando, así que una ejecución de search recibe el nombre sin número.
- test_concurrent_first_events_of_same_command_get_distinct_files (acceptance MUST 2 y 3): ocho ejecuciones de search cuyos primeros eventos compiten en el mismo segundo reciben ocho ficheros distintos (sin número, _2 a _8), cada uno solo con sus eventos en orden.
- test_numbered_run_keeps_its_file_in_later_seconds (acceptance MUST 2): una ejecución _2 cuyos eventos posteriores caen en segundos siguientes sigue escribiendo en su fichero _2 y no aparece ningún fichero nuevo.
### conftest.py
- pytest_sessionfinish (process, paso 5): solo si todos los tests pasaron y hubo al menos uno, marca constraints, prohibitions y descriptions del bloque 9 en project.db.

## TESTS:
### 1. Un mensaje con un carácter no codificable en UTF-8 hace que `RunLog.record` lance un error
- Línea que lo rompe: src/logs/run_log.py:108 → `line + "\n" for line in self.pending).encode("utf-8")`
- Por qué: el nombre de archivo del mensaje viene de `os.listdir` con un byte no UTF-8, que Python representa como un carácter suelto (`\udce9`). Ese carácter no se puede codificar en UTF-8 y `UnicodeEncodeError` no se captura, porque solo se captura `OSError`. Así `RunLog.record` lanza un error y rompe la regla de que nunca lanza.
- Tests que fallan:
  - test_message_with_undecodable_file_name_is_recorded (acceptance MUST 3, MUST NOT 1): un evento cuyo mensaje contiene un nombre de archivo del corpus que no es UTF-8 debe quedar como una línea completa y no lanzar error. `RunLog.record` recibió `make_event("warning", "cannot read data/raw/vllm-0.10.1/docs/caf\udce9.md")` → `UnicodeEncodeError: 'utf-8' codec can't encode character '\udce9' in position 104: surrogates not allowed`

Resuelto: todos los tests pasan (2026-12-09).
