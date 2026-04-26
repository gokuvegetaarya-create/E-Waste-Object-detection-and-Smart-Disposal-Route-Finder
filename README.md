# E-Waste Object Detection

A deep learning project for detecting electronic waste items (Laptops, Mobile phones, Air Conditioners) and helping users find the nearest disposal sites.

## Project Overview

This project uses convolutional neural networks to classify e-waste items and provides integration with a Gradio-based web interface to help users locate appropriate e-waste disposal centers based on their location.

## Features

- **Object Detection**: Classify e-waste items into three categories:
  - Laptops
  - Mobile Phones
  - Air Conditioners (AC)
  
- **Nearest Disposal Site Finder**: Uses geolocation (latitude/longitude) to find the nearest e-waste disposal center
  
- **Web Interface**: Gradio-based user interface for easy interaction

- **Pre/Post-Processing**: Automatic image preprocessing and confidence-based prediction filtering

## Project Structure

```
e waste object detection/
├── README.md                    # This file
├── dl final 1.ipynb            # Main notebook with all components
└── dl part 2.ipynb             # Additional analysis/experiments
```

## Notebooks Overview

### dl final 1.ipynb

Contains the complete pipeline:

1. **Dataset Organization** - Splits images from source folders into train/val directories
   - Source: Mobile, AC, and Laptop image folders
   - Output: Organized dataset with 80/20 train-val split
   
2. **Model Training** - Trains MobileNetV2 on the dataset
   - Architecture: MobileNetV2 (efficient for edge deployment)
   - Loss: CrossEntropyLoss
   - Optimizer: Adam with learning rate 0.001
   - Training duration: 12 epochs
   
3. **Prediction & Inference** - Multiple prediction utilities
   - Single image prediction
   - Batch prediction on folders
   - Safe model loading with multiple format support
   
4. **Gradio Web Interface** - User-friendly web UI
   - Image upload for detection
   - Latitude/longitude input for location
   - Display nearest disposal site and distance

## Setup & Installation

### Prerequisites

- Python 3.8+
- CUDA-enabled GPU (optional but recommended)

### Install Dependencies

```bash
pip install torch torchvision torchaudio
pip install gradio
pip install pillow
pip install matplotlib
```

### Dataset Preparation

1. Organize your e-waste images into folders:
   ```
   C:\Users\avnis\OneDrive\Desktop\
   ├── Mobile_image/
   ├── Mobile_image\air_condition/
   └── images/
   ```

2. Run the dataset organization cell to create train/val split:
   - Splits images with 80% train, 20% validation
   - Creates organized folder structure

## Usage

### Training the Model

1. Open `dl final 1.ipynb`
2. Update the paths in the "Configurations" section to match your dataset location
3. Run the training cell
4. Model will be saved as `model.pth`

### Making Predictions

#### Single Image Prediction

```python
from pathlib import Path
result = predict_path(
    img_or_folder=r"path\to\image.jpg",
    model_path=r"path\to\model.pth",
    classes=["Laptop", "Mobile", "AC"]
)
print(result)
```

#### Batch Prediction

```python
results = predict_path(
    img_or_folder=r"path\to\image_folder",
    model_path=r"path\to\model.pth"
)
```

### Launch Web Interface

Run the Gradio interface cell to start the web UI:

```bash
python -c "from e_waste_simple_fixed import demo; demo.launch()"
```

Then:
1. Upload an e-waste image
2. Enter your latitude and longitude
3. Click Submit
4. View detected device type, confidence, and nearest disposal site

## Model Details

### Architecture
- **Base Model**: MobileNetV2 (ImageNet pre-trained)
- **Input Size**: 224×224 pixels
- **Output Classes**: 3 (Laptop, Mobile, AC)
- **Last Layer**: Linear(1280, 3)

### Normalization
- Uses ImageNet mean: [0.485, 0.456, 0.406]
- Uses ImageNet std: [0.229, 0.224, 0.225]

### Performance Metrics
- Validation accuracy tracked per epoch
- Loss curves plotted for train/validation
- Confidence scores provided for predictions

## Disposal Sites Database

Hardcoded disposal centers in Mumbai (customizable):

| Device Type | Location Examples |
|---|---|
| Laptop | Fort, Andheri, Kurla |
| Mobile | Dadar, Chembur, Powai |
| AC | Ghatkopar, Sion, Kandivali |

## Troubleshooting

### Model Loading Issues

- **Weights-only Error**: Some PyTorch versions require `weights_only=False`
  - Solution: Already handled in `safe_torch_load()` function
  
- **Model Not Found**: Check if `model.pth` exists in the expected directory
  - Default search locations: Desktop, current directory, dataset folder

- **Class Name Mismatch**: Ensure class order matches training
  - Typically: ["Laptop", "Mobile", "AC"] (alphabetical or dataset folder order)

### Poor Prediction Accuracy

- Verify dataset quality and class balance
- Ensure preprocessing parameters match training (224×224, normalization)
- Check image format compatibility (.jpg, .png, .bmp, etc.)
- Consider retraining with more epochs or different learning rate

### Geolocation Issues

- Verify latitude/longitude are in correct format
- Test with Mumbai coordinates: lat=19.0760, lon=72.8777

## File Formats

**Supported Image Formats**:
- .jpg, .jpeg, .png, .bmp, .gif, .tiff, .webp

**Model Formats**:
- `.pth` - PyTorch state dict or full model
- Class mapping: `class_to_idx.json` (optional)

## Notes

- Dataset paths in notebooks are hardcoded; update them for your environment
- Model training uses GPU if available, falls back to CPU
- Disposal sites are example locations; update with real sites for production
- Images are automatically resized to 224×224 for consistent input

## Future Improvements

- Add more e-waste categories (TVs, Refrigerators, etc.)
- Integrate with real disposal center database APIs
- Implement model quantization for mobile deployment
- Add confidence threshold adjustment in UI
- Multi-item detection (detect multiple items in one image)

## License

[Specify your license here]

## Contact

[Your contact information]
