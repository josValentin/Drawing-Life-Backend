Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
venv\Scripts\activate

python -m pip install --upgrade pip
pip install fastapi uvicorn opencv-python numpy

python -m pip install python-multipart

uvicorn main:app --reload