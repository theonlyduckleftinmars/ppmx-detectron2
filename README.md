# !!!The bread and butter of this project is not the web app! Please consider the python notebook as the main working file.
# !!!The web app was just created to be visualize results and download annotations in a much cleaner interface
# !!!If you wish to update the web app with an improved model refer to app.py when updating the backend




# Quick Start Guide For Running the Web App:

1. Add your trained models (rename to model_final.pth)
Add model_final (room and doorway) to the room_model and doorway_model directories respectively.
Copy model_final.pth files from Colab to these folders

2. Start backend
cd backend
pip install -r requirements.txt

# You need to install detectron2 separately
pip install git+https://github.com/facebookresearch/detectron2.git

python app.py

4. Start frontend (new terminal)
cd frontend
npm install
npm run dev
