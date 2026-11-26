
{
"recalls_k:"[
  {
  "Recall_N": int(la N del recall),
  "Recall@N": float(el recall),
  },
  {
  "Recall_N": int(la N del recall),
  "Recall@N": float(el recall),
  }
],
"retrievals_and_answers":
[
  {
  "question_id":str,
  "question": str,
  "first_correct": [
  {
    "font_id": int,
    "position": int
  },
  {
    "font_id": int,
    "position": int
  }  
  ],
  "n_corrects": int,
  "total": int,
  "%_correct": float(n_corrects/total)
  "found":
  [
    {
      "file_path": str,
      "first_character_index":int,
      "last_character_index": int,
      "touches": [
        {
          "correct_id": int,
          "IoU": float
        }
      ]
    },
    {
      "file_path": str,
      "first_character_index":int,
      "last_character_index": int,
      "touches": [
        {
          "correct_id": int,
          "IoU": float
        }
      ]
    }
  ],
    "correct":
[    
    {
      "id": int(incremental),
      "file_path": str,
      "first_character_index": int,
      "last_character_index": int,
    },
    {
      "id": int(incremental),
      "file_path": str,
      "first_character_index": int,
      "last_character_index": int,
    }    
    ] 
  }
],
"index_version": str,
"max_chunk_size": int,
"method": str,
"student_search_results_path": str,
"dataset_path": str,
"date": str(fecha y hora de la ejecución)
}
