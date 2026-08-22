#TODO: current free plan for roboflow does not allow program to work b/c free plan does not allow use of the model so if project wants to be reinstated, plan must be upgraded

from fastapi import FastAPI, Request, File, UploadFile
from roboflow import analyze_image
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import os

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(request, "home.html")

@app.get("/analyze/single/{single_path}")
def analyze_single(request: Request, single_path: str):
    image_path = os.path.join("static", "training", single_path)
    objects = analyze_image(image_path)

    return templates.TemplateResponse(
        request, 
        "single.html", 
        {"objects": objects, "image": single_path}
    )

@app.post("/analyze/webcam/frame")
async def analyze_frame(image: UploadFile = File(...)):
    capture_path = Path("static/captures/latest.jpg")

    with open(capture_path, "wb") as f:
        f.write(await image.read())
    
    objects = analyze_image(str(capture_path))
    return {"objects": objects}

@app.get("/analyze/webcam/")
def analyze_webcam(request: Request):
    return templates.TemplateResponse(
        request,
        "webcam.html"
    )