# Danger Detection using Machine Learning

A two-stage computer vision pipeline that finds people in an image and then checks whether each person appears to pose a danger, such as holding a weapon. It is built on YOLOv11 object detection.

## About the Project

I created this for my **DATA 202** class, where the assignment was to train an AI model. I worked on it with Marco Virtudazo.

We started out trying to build a stock market prediction model. After running into major problems, we switched to something more practical: using machine learning to support safety and security.

**The question:** in an increasingly unpredictable world, how can machine learning be used to detect and locate people in images, and to flag potentially dangerous or suspicious activity?

## How It Works

The system chains two models:

```
Input image
    |
    v
[Model 1: People detection]      YOLOv11, finds every "person" and draws a bounding box
    |
    v
Crop each detected person
    |
    v
[Model 2: Danger detection]      YOLOv11, checks each crop for weapons / dangerous activity
    |
    v
Output: which people look dangerous
```

1. **Detect people.** The first model predicts bounding boxes for people in a new, unseen image.
2. **Crop.** Each detected person is cropped out and saved to a `cropped_person_images` folder. HEIC photos from an iPhone are supported through `pillow_heif`.
3. **Classify danger.** The second model runs on every crop (confidence threshold 0.30) to decide whether the person is holding a weapon or doing something dangerous.

## Tech Stack

| Area | Tools |
| --- | --- |
| Language | Python |
| Models | YOLOv11 (`yolo11s`) via Ultralytics |
| Datasets | Roboflow Universe |
| Image handling | Pillow, `pillow_heif` |
| Analysis and plots | pandas, NumPy, Matplotlib, Seaborn, scikit-learn |
| Training environment | Google Colab (T4 GPU) and Google Drive |

## Datasets

Both datasets come from Roboflow Universe and were filtered by hand for accuracy:

- **People detection:** [Leo Ueno's People Detection dataset](https://universe.roboflow.com/leo-ueno/people-detection-o4rdr) has over 7,000 annotated images in varied environments and lighting.
- **Danger detection:** [Violence Prediction in Surveillance Videos](https://universe.roboflow.com/al-azhar-unversity/violence-prediction-in-surveillance-videos) from Al-Azhar University.

## Training

- Base model: `yolo11s.pt`
- Image size: 640
- Epochs: 15 for the final models, with a 10-epoch run for comparison
- Training took about 7 minutes per epoch. We found that 15 epochs and an image size of 640 gave the best detections, and 15 was the most the Colab T4 GPU could handle.

## Results

- **People detection works well.** It finds most people accurately, with a few misidentified or missed individuals. Larger, clearer subjects get higher confidence, while small or distant people are harder to detect.
- **Danger detection is weak.** The confusion matrix and validation predictions show many false positives and misdetections.

The notebook also includes a bivariate analysis of bounding box area against confidence, and of aspect ratio against confidence.

Sample outputs are in [`results/`](results/).

### What we would do next
- Train the danger model on a custom dataset instead of an open-source one.
- Treat danger detection as classification of cropped regions rather than object detection.
- Train for more epochs on stronger hardware.

## Repository Structure

```
.
├── ImageRecognitionPeople.ipynb   Full notebook: data, training, analysis, pipeline
├── models/
│   ├── people_10epochs/           People detector, 10-epoch run (best.pt, last.pt)
│   ├── people_15epochs/best.pt    People detector, 15 epochs (final)
│   ├── danger_15epochs.pt         Danger detector, 15 epochs (final)
│   └── danger_recognition.pt      Earlier danger detector
├── results/                       Label vs. prediction samples and training plot
└── docs/Final Presentation.docx   Presentation write-up
```

## Running It

1. Open `ImageRecognitionPeople.ipynb` in Google Colab with a GPU runtime.
2. Install dependencies:
   ```bash
   pip install "ultralytics<=8.3.40" supervision roboflow pillow_heif
   ```
3. To download the datasets, replace `YOUR_ROBOFLOW_API_KEY` in the notebook with your own [Roboflow](https://roboflow.com) API key.
4. The notebook uses Google Drive paths (`/content/drive/MyDrive/Data202 Final Project/...`). Point them at the files in `models/`.

To run the pretrained models directly:

```python
from ultralytics import YOLO

people_model = YOLO("models/people_15epochs/best.pt")
danger_model = YOLO("models/danger_15epochs.pt")

people_model("your_image.jpg", save=True)
```

## Limitations

This is a class project, not a production security system. The danger model has low accuracy, so it should not be used for real decisions about people.

## Authors

- Ivan Widjanarko
- Marco Virtudazo

## Sources

- Roboflow. [YOLOv11 Tutorial: Train YOLOv11 Object Detection on Custom Dataset](https://github.com/roboflow/notebooks/blob/main/notebooks/train-yolo11-object-detection-on-custom-dataset.ipynb)
- Roboflow Universe. [People Detection Dataset](https://universe.roboflow.com/leo-ueno/people-detection-o4rdr)
- Roboflow Universe. [Violence Prediction in Surveillance Videos Dataset](https://universe.roboflow.com/al-azhar-unversity/violence-prediction-in-surveillance-videos)
