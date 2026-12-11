#!/bin/bash

RUN_DIR="Submit_Script"
LIST_FILE="$RUN_DIR/Script_List_id"

START=1
END=200

count=1

while IFS= read -r script_name; do

    if (( count >= START && count <= END )); then
        script_path="$RUN_DIR/$script_name"
        sbatch "$script_path"
    fi

    ((count++))

done < "$LIST_FILE"