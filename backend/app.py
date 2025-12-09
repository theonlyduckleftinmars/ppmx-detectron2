import os
import io
import json
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import torch

# Detectron2 imports
import detectron2
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.structures import Instances, Boxes

app = FastAPI(
    title="Floor Plan Annotator API",
    description="Detect rooms and doorways in architectural floor plans",
    version="1.0.0"
)

# CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "./models"))
ROOM_MODEL_PATH = MODEL_DIR / "room_model" / "model_final.pth"
DOORWAY_MODEL_PATH = MODEL_DIR / "doorway_model" / "model_final.pth"
TEMP_DIR = Path("./temp")
TEMP_DIR.mkdir(exist_ok=True)

class FloorPlanPredictor:
    """Dual model predictor for rooms and doorways."""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
            
        print("Loading models...")

        self.room_cfg = get_cfg()
        self.room_cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        ))
        self.room_cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
        self.room_cfg.MODEL.WEIGHTS = str(ROOM_MODEL_PATH)
        self.room_cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.15
        self.room_cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.85
        self.room_cfg.TEST.DETECTIONS_PER_IMAGE = 600

        self.doorway_cfg = get_cfg()
        self.doorway_cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        ))
        self.doorway_cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
        self.doorway_cfg.MODEL.ANCHOR_GENERATOR.SIZES = [[8], [16], [24], [32], [48]]
        self.doorway_cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[0.2, 0.5, 1.0, 2.0, 5.0]]
        self.doorway_cfg.MODEL.WEIGHTS = str(DOORWAY_MODEL_PATH)
        self.doorway_cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        self.doorway_cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.4
        self.doorway_cfg.TEST.DETECTIONS_PER_IMAGE = 300

        if not torch.cuda.is_available():
            self.room_cfg.MODEL.DEVICE = "cpu"
            self.doorway_cfg.MODEL.DEVICE = "cpu"
            print("CUDA not available, using CPU")
        else:
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")

        try:
            self.room_predictor = DefaultPredictor(self.room_cfg)
            self.doorway_predictor = DefaultPredictor(self.doorway_cfg)
            print("Models loaded successfully!")
            self._initialized = True
        except Exception as e:
            print(f"Error loading models: {e}")
            raise
    
    @staticmethod
    def simplify_polygon(polygon: np.ndarray, epsilon_ratio: float = 0.01) -> np.ndarray:
        if len(polygon) < 3:
            return polygon
        
        polygon = polygon.reshape(-1, 1, 2).astype(np.float32)
        perimeter = cv2.arcLength(polygon, closed=True)
        epsilon = epsilon_ratio * perimeter
        simplified = cv2.approxPolyDP(polygon, epsilon, closed=True)
        
        return simplified.reshape(-1, 2)
    
    @staticmethod
    def straighten_polygon(polygon: np.ndarray, angle_threshold: float = 15.0) -> np.ndarray:
        if len(polygon) < 4:
            return polygon
        
        straightened = []
        for i in range(len(polygon)):
            p1 = polygon[i]
            p2 = polygon[(i + 1) % len(polygon)]
            
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            angle = np.abs(np.degrees(np.arctan2(dy, dx)))
            
            new_p1 = p1.copy()
            if angle < angle_threshold or angle > (180 - angle_threshold):
                new_p1[1] = p1[1]
            elif abs(angle - 90) < angle_threshold:
                new_p1[0] = p1[0]
            
            straightened.append(new_p1)
        
        return np.array(straightened)
    
    @staticmethod
    def mask_to_polygon(mask: np.ndarray) -> Optional[np.ndarray]:
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            return None
        
        largest = max(contours, key=cv2.contourArea)
        return largest.reshape(-1, 2)
    
    @staticmethod
    def mask_to_bounding_rect(mask: np.ndarray) -> Optional[np.ndarray]:

        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            return None
        
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect)
        
        return box.astype(np.int32)
    
    def predict(self, image: np.ndarray) -> Dict:

        results = {
            "rooms": [],
            "doorways": []
        }

        room_outputs = self.room_predictor(image)
        room_instances = room_outputs["instances"].to("cpu")
        
        for i in range(len(room_instances)):
            mask = room_instances.pred_masks[i].numpy()
            score = room_instances.scores[i].item()
            box = room_instances.pred_boxes[i].tensor.numpy()[0]
            
            polygon = self.mask_to_polygon(mask)
            if polygon is not None:
                polygon = self.simplify_polygon(polygon, epsilon_ratio=0.02)
                polygon = self.straighten_polygon(polygon)
                
                results["rooms"].append({
                    "polygon": polygon.tolist(),
                    "bbox": box.tolist(),
                    "score": float(score)
                })

        doorway_outputs = self.doorway_predictor(image)
        doorway_instances = doorway_outputs["instances"].to("cpu")
        
        for i in range(len(doorway_instances)):
            mask = doorway_instances.pred_masks[i].numpy()
            score = doorway_instances.scores[i].item()
            box = doorway_instances.pred_boxes[i].tensor.numpy()[0]
            
            rect = self.mask_to_bounding_rect(mask)
            if rect is not None:
                results["doorways"].append({
                    "polygon": rect.tolist(),
                    "bbox": box.tolist(),
                    "score": float(score)
                })
        
        return results
    
    def create_visualization(self, image: np.ndarray, results: Dict) -> np.ndarray:
        vis_image = image.copy()
        
        room_color = (0, 255, 0)
        doorway_color = (255, 165, 0)

        for room in results["rooms"]:
            pts = np.array(room["polygon"], dtype=np.int32)
            cv2.polylines(vis_image, [pts], True, room_color, 2)
            overlay = vis_image.copy()
            cv2.fillPoly(overlay, [pts], room_color)
            cv2.addWeighted(overlay, 0.15, vis_image, 0.85, 0, vis_image)

        for door in results["doorways"]:
            pts = np.array(door["polygon"], dtype=np.int32)
            cv2.polylines(vis_image, [pts], True, doorway_color, 3)
            overlay = vis_image.copy()
            cv2.fillPoly(overlay, [pts], doorway_color)
            cv2.addWeighted(overlay, 0.4, vis_image, 0.6, 0, vis_image)
        
        return vis_image

predictor: Optional[FloorPlanPredictor] = None


def get_predictor() -> FloorPlanPredictor:
    global predictor
    if predictor is None:
        predictor = FloorPlanPredictor()
    return predictor

def create_cvat_coco(results: Dict, image_name: str, width: int, height: int) -> Dict:
    coco_output = {
        "info": {
            "description": "Floor Plan Annotations - Auto Generated",
            "date_created": datetime.now().isoformat(),
            "version": "1.0"
        },
        "licenses": [],
        "categories": [
            {"id": 1, "name": "Room", "supercategory": "structure"},
            {"id": 2, "name": "Doorway", "supercategory": "structure"}
        ],
        "images": [{
            "id": 1,
            "file_name": image_name,
            "width": width,
            "height": height
        }],
        "annotations": []
    }
    
    ann_id = 1

    for room in results["rooms"]:
        polygon = room["polygon"]
        segmentation = [coord for point in polygon for coord in point]
        
        pts = np.array(polygon)
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        bbox = [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)]
        area = float(cv2.contourArea(pts.astype(np.float32)))
        
        coco_output["annotations"].append({
            "id": ann_id,
            "image_id": 1,
            "category_id": 1,
            "segmentation": [segmentation],
            "bbox": bbox,
            "area": area,
            "iscrowd": 0,
            "attributes": {"confidence": room["score"]}
        })
        ann_id += 1

    for door in results["doorways"]:
        polygon = door["polygon"]
        segmentation = [coord for point in polygon for coord in point]
        
        pts = np.array(polygon)
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        bbox = [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)]
        area = float(cv2.contourArea(pts.astype(np.float32)))
        
        coco_output["annotations"].append({
            "id": ann_id,
            "image_id": 1,
            "category_id": 2,
            "segmentation": [segmentation],
            "bbox": bbox,
            "area": area,
            "iscrowd": 0,
            "attributes": {"confidence": door["score"]}
        })
        ann_id += 1
    
    return coco_output

# endpoints vvv

@app.get("/")
async def root():

    return {
        "status": "running",
        "service": "Floor Plan Annotator API",
        "models_loaded": predictor is not None and predictor._initialized
    }


@app.get("/health")
async def health():

    cuda_available = torch.cuda.is_available()
    return {
        "status": "healthy",
        "cuda_available": cuda_available,
        "gpu": torch.cuda.get_device_name(0) if cuda_available else None,
        "room_model": ROOM_MODEL_PATH.exists(),
        "doorway_model": DOORWAY_MODEL_PATH.exists()
    }


@app.post("/annotate")
async def annotate_floor_plan(file: UploadFile = File(...)):

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    
    h, w = image.shape[:2]

    pred = get_predictor()
    results = pred.predict(image)
    
    return {
        "success": True,
        "image": {
            "name": file.filename,
            "width": w,
            "height": h
        },
        "detections": {
            "rooms": len(results["rooms"]),
            "doorways": len(results["doorways"])
        },
        "results": results
    }


@app.post("/annotate/full")
async def annotate_full(file: UploadFile = File(...)):

    import base64

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    
    h, w = image.shape[:2]

    pred = get_predictor()
    results = pred.predict(image)

    cvat_coco = create_cvat_coco(results, file.filename, w, h)

    vis_image = pred.create_visualization(image, results)
    _, vis_buffer = cv2.imencode('.png', vis_image)
    vis_base64 = base64.b64encode(vis_buffer).decode('utf-8')
    
    return {
        "success": True,
        "image": {
            "name": file.filename,
            "width": w,
            "height": h
        },
        "detections": {
            "rooms": len(results["rooms"]),
            "doorways": len(results["doorways"])
        },
        "results": results,
        "cvat_coco": cvat_coco,
        "visualization": f"data:image/png;base64,{vis_base64}"
    }


@app.post("/export/cvat")
async def export_cvat(file: UploadFile = File(...)):

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    
    h, w = image.shape[:2]

    pred = get_predictor()
    results = pred.predict(image)

    cvat_coco = create_cvat_coco(results, file.filename, w, h)

    json_bytes = json.dumps(cvat_coco, indent=2).encode('utf-8')
    
    return StreamingResponse(
        io.BytesIO(json_bytes),
        media_type="application/json",
        headers={
            "Content-Disposition": f"attachment; filename=annotations_{Path(file.filename).stem}.json"
        }
    )


@app.post("/export/visualization")
async def export_visualization(file: UploadFile = File(...)):

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    pred = get_predictor()
    results = pred.predict(image)

    vis_image = pred.create_visualization(image, results)
    _, vis_buffer = cv2.imencode('.png', vis_image)
    
    return StreamingResponse(
        io.BytesIO(vis_buffer.tobytes()),
        media_type="image/png",
        headers={
            "Content-Disposition": f"attachment; filename=visualization_{Path(file.filename).stem}.png"
        }
    )

@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    print("=" * 50)
    print("PPMx Floor plan Annotator API Starting...")
    print("=" * 50)

    if not ROOM_MODEL_PATH.exists():
        print(f"Room model not found: {ROOM_MODEL_PATH}")
        print("   Please copy model_final.pth to models/room_model/")
    
    if not DOORWAY_MODEL_PATH.exists():
        print(f"Doorway model not found: {DOORWAY_MODEL_PATH}")
        print("   Please copy model_final.pth to models/doorway_model/")
    
    if ROOM_MODEL_PATH.exists() and DOORWAY_MODEL_PATH.exists():
        get_predictor()
    
    print("=" * 50)
    print("API Ready!")
    print("Docs: http://localhost:8000/docs")
    print("=" * 50)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
