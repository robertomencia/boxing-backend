# Boxing Video Analyzer (Prototype)

## Install
pip install -r requirements.txt

## Run
uvicorn app.main:app --reload

## Use
POST /analyze with a boxing video file.


ejmplo de curl

  curl.exe --form "file=@C:/Users/roberto.mencia/OneDrive - SoftwareOne/Documents/Downloads/OL.0001.Boxing Men's Fly 48-52kg Final Tokyo 2020 - [Round 1].mp4" http://127.0.0.1:8000/analyze
