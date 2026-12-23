# docker front

## Probado

### test_docker_front_page.py

- test_publishes_only_on_host_loopback (acceptance MUST NOT 1, outputs 2, prohibitions 6): comprueba con docker port que api solo se publica en 127.0.0.1:1024 y front solo en 127.0.0.1:5173.
- test_page_answers_200_with_html (outputs 3): comprueba que GET / responde 200 con HTML.
- test_intro_video_answers_200_as_mp4 (outputs 3): comprueba que GET /intro.mp4 responde 200 y que el contenido es un mp4 de verdad, no la página.
- test_background_photo_is_an_image (definition, foto de fondo): comprueba que /bg_rag.png responde 200 con tipo imagen.
- test_page_files_load_from_the_front_container (definition, frontend en Docker): comprueba que la página enlaza al menos un script y que cada uno responde 200 como JavaScript.
- test_page_does_not_load_fonts_from_internet (definition, fuentes dentro del proyecto): comprueba que ni la página ni los archivos que enlaza piden fuentes a Google Fonts.

### test_docker_front_api.py

- test_health_reports_the_index_copied_in_the_image (outputs 1 y 4, outputs 1 del bloque 18, constraints 6): comprueba que /health responde 200 con index_loaded en true y con el campo action_suggest.
- test_search_returns_k_sources_with_each_method (acceptance MUST 1, constraints 7, descriptions 2): comprueba que /search con k = 5 devuelve 5 fuentes con lexical, semantic y hybrid.
- test_search_source_has_what_the_bubble_shows (definition, burbuja de search): comprueba que cada fuente trae un archivo .py, .md o .txt y un carácter inicial menor que el final.
- test_no_source_is_wider_than_2000_characters (prohibitions 2): comprueba que, con k = 200, ninguna fuente pasa de 2000 caracteres.
- test_search_uses_lexical_when_no_method_is_sent (outputs 2 del bloque 18): comprueba que /search sin method da las mismas fuentes que con lexical.
- test_search_respects_the_smallest_k (outputs 2 del bloque 18, definition): comprueba que k = 0 da una lista vacía y k = 1 da una sola fuente.
- test_search_accepts_k_larger_than_the_index (definition, K válido): comprueba que k = 1000000 responde 200 con fuentes.
- test_search_returns_the_question_as_it_was_written (definition, pregunta libre): comprueba que una pregunta con símbolos de URL, acentos, comillas o barra invertida vuelve sin cambios.
- test_repeated_search_has_a_new_question_id (outputs 2 del bloque 18): comprueba que tres /search iguales tienen tres question_id distintos.
- test_repeated_search_has_the_same_sources (constraints 13): comprueba que repetir un /search da las mismas fuentes.
- test_answer_reads_its_sources_inside_the_container (acceptance MUST 1, definition, constraints 8): comprueba con los tres métodos que /answer devuelve fuentes y una respuesta que no es la fija de "sin fuentes".
- test_repeated_answer_has_a_new_question_id (outputs 3 del bloque 18): comprueba que dos /answer iguales tienen question_id distintos.
- test_answer_with_a_large_k_ends_before_the_grace_period (definition, periodo de gracia): comprueba que /answer con k = 100 responde 200 en menos de 900 segundos.
- test_value_error_is_400_with_a_text (outputs 4, outputs 4 del bloque 18): comprueba en /search y /answer que k negativo, consulta vacía, consulta de solo espacios y método desconocido dan 400 con un texto.
- test_answer_with_k_zero_is_400 (outputs 4 del bloque 18): comprueba que /answer con k = 0 da 400 con un texto.
- test_query_with_no_indexed_term_is_400 (outputs 4 del bloque 18): comprueba en /search y /answer que una consulta sin términos indexados da 400 con el mensaje exacto.
- test_wrong_parameter_is_422_with_a_list (outputs 4 del bloque 18): comprueba en /search y /answer que la falta de query y un k de texto, decimal o vacío dan 422 con la lista de errores completa.
- test_search_works_after_a_series_of_errors (acceptance MUST 5, outputs 4 del bloque 18): comprueba que /search responde 200 después de varios errores seguidos.
- test_errors_leave_no_traceback_in_the_log (prohibitions 5): comprueba que varios errores seguidos no añaden ningún traceback al log de api.

### test_docker_front_cors.py

- test_chat_page_can_read_each_response (acceptance MUST 1, outputs 5): comprueba que /health, /search y /answer dan permiso al origen http://localhost:5173.
- test_chat_page_can_read_the_message_of_an_error (acceptance MUST 5): comprueba que los errores 400 y 422 de /search y /answer también llevan ese permiso.
- test_chat_page_can_read_the_response_to_a_20_digit_k (acceptance MUST 5, definition): comprueba que la respuesta de /search a un k de 20 cifras lleva ese permiso, sea cual sea su estado.
- test_other_origins_have_no_permission (outputs 5, definition): comprueba que http://127.0.0.1:5173 y http://localhost:5174 no reciben permiso.

### test_docker_front_image.py

- test_data_does_not_come_from_a_volume (definition, datos de Docker, outputs 1): comprueba que el contenedor api no tiene montado ningún volumen en /app ni en /app/data.
- test_torch_is_cpu_only (definition, constraints 18): comprueba que el contenedor api tiene la librería de torch para CPU y no la de CUDA.

### test_docker_front_no_index.py

- test_health_with_no_index_suggests_the_action (outputs 1 del bloque 18): comprueba que, sin índice activo, /health responde 200 con index_loaded en false y una acción sugerida.
- test_no_index_is_503_with_the_action (outputs 4, outputs 4 del bloque 18): comprueba que, sin índice activo, /search y /answer dan 503 con "run index first".
- test_chat_page_can_read_the_error_of_no_index (acceptance MUST 5): comprueba que ese error 503 lleva el permiso para el origen de la página del chat.

### test_docker_front_stop.py

Cada test se ejecuta en dos casos: con un /answer en curso, y con un /answer en curso y otro esperando.

- test_answer_in_progress_finishes (acceptance MUST 4, outputs 6): comprueba que el /answer en curso termina con 200 y con texto cuando se ejecuta docker compose stop.
- test_stop_shows_no_traceback (acceptance MUST 4, outputs 6, prohibitions 5): comprueba que la parada no añade ningún Traceback ni CancelledError al log de api.
- test_api_exits_with_code_143 (outputs 6): comprueba que el contenedor api sale con código 143.
- test_stop_does_not_print_server_closed (outputs 6): comprueba que la parada no imprime "server closed".
- test_one_command_starts_both_services_again (acceptance MUST 4, outputs 1): comprueba que, tras la parada, docker compose up -d vuelve a dejar en marcha api y front.
