#!/bin/bash
cd /home/gabrielbaeza/PiOpenSourceCloud
./env/bin/uvicorn main:app --host 0.0.0.0 --port 8000
