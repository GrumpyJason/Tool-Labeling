from openai import OpenAI
from pydantic import BaseModel
from inference_sdk import InferenceHTTPClient
import os

#2a. Connect to your workflow (setting up roboflow, gpt, cv2 image clients)
roboflow = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=os.environ["ROBOFLOW_API_KEY"]
)
gpt = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"]
)

#this function shall be used to analyze images (roboflow for object detection, confidence, and bboxes | chatgpt is for reasoning and uncertainty)
def analyze_image(path):
    #2b. Helper functions + classes for file creation and output standardization
    class ReasonItem(BaseModel):
        object: str
        reasoning: str
        confidence: float
    class UncertainItem(BaseModel):
        object: str
        uncertainty: str
        confidence: float
    class ToolAnalysis(BaseModel):
        reasoning: list[ReasonItem]
        uncertainty: list[UncertainItem]
    def create_file(filepath):
        with open(filepath, "rb") as file_content:
            temp = gpt.files.create(
                file = file_content,
                purpose = "vision"
            )

            return temp.id

    # 3. Run your workflow on an image. result stores the results of the ROBOFLOW analysis
    result = roboflow.run_workflow(
        workspace_name="jasons-workspace-tpjo5",
        workflow_id="tool-labeling-training",
        images={
            "image": path # Path to your image file
        },
        use_cache=True # Speeds up repeated requests
    )

    # 4. use results to base chatgpt reasoning + uncertainty explanations
    file_id = create_file(path)

    objs = []
    for obj in result[0]["predictions"]["predictions"]:
        if obj["confidence"] >= 0.5:
            objs.append({"class": obj["class"], "confidence": obj["confidence"]})

    chat_histoy = [
        {
            "role": "system",
            "content": f"You are explaining object detections from a YOLO/ROBOFLOW model. Do not invent new objects and follow exact naming conventions specified in {objs} (even if multiple lights, label all of them as light not light #1, light #2, etc), for each "
            "detection, provide both a short reasoning why each workplace tool/element appears to be what it is and a short description clarifying uncertainties with the detected "
            "objects (reasoning must be separate from uncertainty and output confidence values the same as they are specified in {objs}))."
        },
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": f"Explain these object detections: {objs}"},
                {"type": "input_image", "file_id": file_id}
            ]
        }
    ]
    temp = gpt.responses.parse(
        model = "gpt-5",
        input = chat_histoy,
        text_format = ToolAnalysis,
        store = True
    )
    reason = temp.output_parsed.model_dump()

    reason_dict = {}
    for r in reason["reasoning"]:
        reason_dict[(r["object"], r["confidence"])] = r["reasoning"]
    
    uncertainty_dict = {}
    for u in reason["uncertainty"]:
        uncertainty_dict[(u["object"], u["confidence"])] = u["uncertainty"]

    output = []
    output.append({"image": result[0]["predictions"]["image"]})
    for detected in result[0]["predictions"]["predictions"]:
        if detected["confidence"] >= 0.5:
            output.append({
                "name": detected["class"],
                "confidence": detected["confidence"],
                "bbox": [
                    int(detected["x"] - detected["width"] / 2), 
                    int(detected["y"] - detected["height"] / 2), 
                    int(detected["x"] + detected["width"] / 2),
                    int(detected["y"] + detected["height"] / 2)
                ],
                "reasoning": reason_dict[(detected["class"], detected["confidence"])],
                "uncertainty": uncertainty_dict[(detected["class"], detected["confidence"])]
            })
    return output
