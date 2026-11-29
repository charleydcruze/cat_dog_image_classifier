# Cat, Dog or Neither? Image Classifier (Explainable AI & PWA)

A full-stack computer vision app built with **PyTorch**, **FastAPI** and a **Progressive Web App (PWA)** frontend. It classifies an uploaded image as **Cat**, **Dog** or **Neither** using a fine-tuned ResNet-18, shows a **Grad-CAM** heatmap of the regions that drove the decision, and exports a downloadable **PDF report** via `fpdf2`.

---

## 1. Overview & System Architecture

Deep neural networks are often opaque: a prediction can be right for the wrong reasons (for example, reacting to a sofa rather than a cat). This project puts Explainable AI (XAI) directly into the user workflow, so every prediction comes with a visual explanation.

The system has three layers:

1. **Frontend (GitHub Pages PWA)**: a single-page interface for uploading an image, viewing the result and heatmap, and downloading the report. It also shows a live server-memory monitor and uses a service worker for offline fallback caching.
2. **Inference & Explainability API (FastAPI on Render)**: preprocesses the image, runs the ResNet-18 forward pass, applies a confidence threshold, computes Grad-CAM, and returns the result as JSON.
3. **Reporting (fpdf2)**: turns a prediction payload, including the Base64 heatmap, into an A4 PDF report.

### Live Deployments
* **PWA Frontend**: https://charleydcruze.github.io/cat_dog_image_classifier/
* **API Backend**: https://cat-dog-image-classifier-aow6.onrender.com

> The backend runs on a free-tier style instance, so the first request after a period of inactivity may be slow while the service wakes up.

---

## 2. Key Features

* **Three-class classification**: Cat, Dog or Neither. A dedicated "Other" class lets the model reject images that are not pets instead of forcing a cat/dog answer.
* **Confidence thresholding**: predictions below **88%** confidence are not trusted. A low-confidence cat/dog prediction is reported as *Neither Cat or Dog*, and a low-confidence "Other" prediction is reported as *Uncertain*.
* **Explainable AI (Grad-CAM)**: a heatmap overlay highlights the image regions that most influenced the predicted class.
* **PDF report export**: one-click report with the predicted class, confidence score, class ID and the embedded heatmap.
* **Input validation**: accepts JPEG, PNG and WebP, rejects empty or corrupt files, and enforces a 10 MB size limit.
* **Memory-aware backend**: built for a 512 MB instance. CPU thread pools are capped to one thread, Grad-CAM resources are released after every request, and unused heap memory is returned to the OS with `malloc_trim`.
* **Live memory monitor**: the frontend polls the backend's `/memory` endpoint every 15 seconds and shows a colour-coded usage bar (green below 70%, amber from 70%, red from 85%).
* **Progressive Web App**: web manifest plus a network-first service worker that falls back to cached assets when offline.

---

## 3. Model & Dataset

| Item | Detail |
| :--- | :--- |
| **Architecture** | ResNet-18, initialised with ImageNet weights |
| **Output layer** | Replaced `fc` layer with 3 outputs: `0 = Cat`, `1 = Dog`, `2 = Other` |
| **Fine-tuning** | Early layers frozen; only `layer4` and `fc` are trained |
| **Optimiser / loss** | Adam (lr = 0.001), cross-entropy loss, batch size 16, 5 epochs |
| **Cat & dog data** | Oxford-IIIT Pet dataset, balanced to 1,000 images per class |
| **"Other" data** | 1,000 CIFAR-10 images (airplane, automobile, ship, truck) saved as JPEGs |
| **Class balance** | 1 : 1 : 1 |
| **Input preprocessing** | Resize to 224×224, convert to tensor, normalise with ImageNet mean/std |

---

## 4. Tech Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Machine Learning** | PyTorch, torchvision | ResNet-18 loading, fine-tuning, inference and transforms |
| **Explainable AI** | `grad-cam` (`pytorch_grad_cam`) | Grad-CAM on the last block of `layer4` |
| **Backend** | FastAPI, Uvicorn, `python-multipart` | Async REST API, file uploads, CORS, Pydantic validation |
| **Reporting** | `fpdf2`, Pillow | PDF layout, Base64 image decoding, in-memory buffers |
| **Image handling** | OpenCV (`opencv-python-headless`), NumPy, Pillow | Heatmap colour conversion, JPEG encoding, resizing |
| **Monitoring** | `psutil` (fallback), `/proc/self/status` | Process memory reporting for the `/memory` endpoint |
| **Frontend** | HTML5, CSS3, vanilla JavaScript | Upload UI, `fetch` calls, results card, RAM widget |
| **PWA** | `manifest.json`, `serviceWorker.js` | Installability and offline fallback |
| **Hosting** | Render (backend), GitHub Pages (frontend) | Cloud API and static site delivery |

---

## 5. System Workflow & API Reference

### Data Flow

1. **Upload**: the user selects an image in the PWA and clicks **Analyze Image**.
2. **Request**: the image is sent as `multipart/form-data` to `POST /predict`.
3. **Validation**: the backend checks the file is non-empty, an allowed type, under 10 MB and decodable.
4. **Inference**: the image is resized, normalised and passed through ResNet-18. Softmax gives class probabilities.
5. **Thresholding**: the top class and confidence are mapped to a final label (see below).
6. **Explainability**: Grad-CAM is computed for the predicted class and overlaid on the image.
7. **Response**: JSON containing the label, confidence, class ID and a Base64 heatmap is returned and rendered.
8. **Report**: clicking **Download PDF Report** posts the same payload to `POST /download-report`, which streams back a PDF.

### Label Logic

| Predicted class | Confidence ≥ 0.88 | Confidence < 0.88 |
| :--- | :--- | :--- |
| `0` (Cat) | Cat | Neither Cat or Dog |
| `1` (Dog) | Dog | Neither Cat or Dog |
| `2` (Other) | Neither Cat or Dog | Uncertain |

### Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Basic status message |
| `GET`, `HEAD` | `/health` | Health check, suitable for uptime pingers |
| `GET` | `/memory` | Current process memory usage against the 512 MB limit |
| `POST` | `/predict` | Classify an image and return a Grad-CAM heatmap |
| `POST` | `/download-report` | Generate a PDF report from a prediction payload |

#### `POST /predict`
* **Content-Type**: `multipart/form-data`
* **Payload**: `file` (JPEG, PNG or WebP, max 10 MB)
* **Response (`200 OK`)**:
```json
{
  "class_id": 0,
  "label": "Cat",
  "confidence": 0.9852,
  "heatmap": "data:image/jpeg;base64,..."
}
```
* **Errors**: `400` for an empty, oversized, unsupported or corrupt file.

#### `POST /download-report`
* **Content-Type**: `application/json`
* **Payload**: the JSON returned by `/predict` (`heatmap` is optional)
* **Response (`200 OK`)**: `application/pdf` binary stream with `Content-Disposition: attachment; filename="<label>_Classification_Report.pdf"`
* **Errors**: `500` if PDF generation fails.

#### `GET /memory`
```json
{
  "used_ram_mb": 312.45,
  "limit_ram_mb": 512.0,
  "percentage_used": 61.03
}
```

---

## 6. Repository Structure

| File / Directory | Component | Description |
| :--- | :--- | :--- |
| `backend.py` | FastAPI backend | Defines all routes, loads the model and weights, runs inference and Grad-CAM, applies thresholding, generates PDFs and tracks memory. |
| `train.py` | Training | Fine-tunes ResNet-18 on the three-class dataset and saves `cat_dog_resnet18.pth`. |
| `get_clean_data.py` | Data download | Downloads the Oxford-IIIT Pet dataset via torchvision and sorts images into `dataset/cats` and `dataset/dogs`. |
| `sort_and_balance.py` | Data balancing | Rebuilds `dataset/cats` and `dataset/dogs` with a seeded random sample of 1,000 images each. |
| `get_other_data.py` | "Other" class data | Downloads CIFAR-10 and saves 1,000 non-pet images (airplane, automobile, ship, truck) to `dataset/other`. |
| `requirements.txt` | Dependencies | Python packages for the backend and data scripts. |
| `index.html` | Frontend | Upload form, results card, heatmap view, PDF button and RAM monitor. |
| `serviceWorker.js` | PWA caching | Network-first fetch strategy with cache fallback. |
| `manifest.json` | PWA metadata | App name, start URL, display mode and icons. |
| `CSS/style.css` | Styling | Responsive layout using CSS design tokens. |
| `cat_dog_resnet18.pth` | Model weights | Generated by `train.py`; not stored in the repository. |

---

## 7. Local Development

### Prerequisites
* Python 3.10 or 3.11 recommended
* Git

### Step 1: Clone the repository
```bash
git clone https://github.com/charleydcruze/cat_dog_image_classifier.git
cd cat_dog_image_classifier
```

### Step 2: Create a virtual environment
* **macOS / Linux**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```
* **Windows (PowerShell)**:
  ```powershell
  python -m venv venv
  .\venv\Scripts\activate
  ```

### Step 3: Install dependencies
Install CPU-only PyTorch first to save disk space and RAM, then the remaining packages:
```bash
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Step 4: Build the dataset and train the model
Run the scripts in this order:
```bash
# 1. Download Oxford-IIIT Pets (also creates dataset/cats and dataset/dogs)
python3 get_clean_data.py

# 2. Balance cats and dogs to 1,000 images each
python3 sort_and_balance.py

# 3. Download and save 1,000 "Other" images from CIFAR-10
python3 get_other_data.py

# 4. Fine-tune ResNet-18 and save cat_dog_resnet18.pth
python3 train.py
```
The resulting `dataset/` folder should contain `cats/`, `dogs/` and `other/`, which `ImageFolder` maps to class indices 0, 1 and 2.

### Step 5: Run the backend
```bash
uvicorn backend:app --reload --host 0.0.0.0 --port 8000
```
The API is then available at `http://localhost:8000`. If `cat_dog_resnet18.pth` is missing, the server starts but prints a warning and uses an untrained output layer.

### Step 6: Run the frontend
```bash
python3 -m http.server 8080
```
Open `http://localhost:8080`.

> **Pointing the frontend at your local backend:** `index.html` calls the deployed Render URL, and the backend's CORS policy only allows `https://charleydcruze.github.io`. To test locally, change the three `fetch` URLs in `index.html` to `http://localhost:8000`, and add `http://localhost:8080` to `allow_origins` in `backend.py`.

### Deploying the backend (Render)
Use a start command such as:
```bash
uvicorn backend:app --host 0.0.0.0 --port $PORT
```
Thread limits (`OMP_NUM_THREADS`, `MKL_NUM_THREADS` and others) are set inside `backend.py`, so no extra environment variables are required for them.

---

## 8. How It Works

### Grad-CAM Pipeline
1. **Target layer**: activations are captured from the final block of ResNet-18's `layer4` (`model.layer4[-1]`).
2. **Gradients**: the gradient of the predicted class score is computed with respect to those activation maps.
3. **Weighting**: gradients are globally average-pooled to weight each feature map by importance.
4. **Heatmap**: the weighted maps are combined and passed through ReLU, then overlaid on the 224×224 image using OpenCV's JET colour map.

Because Grad-CAM needs gradients through `layer4`, the backend keeps `layer4` and `fc` gradient-enabled while the rest of the network stays frozen.

### Memory Management
Each `/predict` call releases the Grad-CAM hooks, clears model gradients, drops tensor references, runs `gc.collect()` and calls `malloc_trim(0)`. This keeps the process within a 512 MB container across repeated requests.

### PDF Report Generation (`fpdf2`)
1. **Validation**: the JSON body is parsed into a Pydantic `ReportData` model.
2. **Decoding**: the Base64 data URL is decoded into JPEG bytes and re-saved to an in-memory buffer.
3. **Layout**: a title, a "Classification Summary" (class, confidence, class ID) and the heatmap, centred at 140 mm width.
4. **Delivery**: the PDF bytes are returned with `application/pdf` headers.

---

## 9. Limitations

* **"Other" is narrow.** The Other class is trained only on low-resolution CIFAR-10 vehicles (airplanes, cars, ships, trucks). Other kinds of images, such as other animals, people or food, may be misclassified or fall back to the 88% confidence threshold.
* **Other animals can look like cats or dogs.** Foxes, wolves, rabbits and similar animals are not in the training data.
* **Class ID is a model index, not an ImageNet ID.** `0`, `1` and `2` refer to this model's own output classes.
* **Free-tier hosting.** Expect cold starts and a hard 512 MB memory ceiling.

---

## 10. Author & License

* **Developer**: charleydcruze
* **License**: MIT
