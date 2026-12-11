#!/bin/bash

RESULT_DIR="RESULT"
WORK_DIR="Working_Folder"

mkdir -p "${RESULT_DIR}"

for item in "${WORK_DIR}"/*; do

    name=$(basename "$item")

    tar -czf "${RESULT_DIR}/${name}.tar.gz" -C "${WORK_DIR}" "${name}"
done


