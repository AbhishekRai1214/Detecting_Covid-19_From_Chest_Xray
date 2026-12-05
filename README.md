# Project 1 — COVID-19 Chest X-Ray Classifier

Radiograph Lab is a deep learning project that classifies frontal chest X-rays into two dataset categories, **COVID** and **non-COVID**. A TensorFlow/Keras convolutional neural network learns from labeled radiographs. FastAPI loads its saved checkpoint and receives image uploads. The React workbench previews the image and displays both class scores and processing time.

This is an educational prototype. Use de-identified images. The scores are uncalibrated, and the model has no clinical validation.

```text
Training     Radiographs → deduplicate and split → train CNN → evaluate → model.keras + report.json
Prediction  React upload → FastAPI validation → shared preprocessing → CNN → label and class scores
```

## 1. Get the dataset

Download the public [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) and review the dataset's terms on Kaggle. The uploaded tutorial cites a CT dataset even though it presents a chest X-ray app. This project uses radiographs so that the input modality matches both during training and inference. The download contains four image categories and corresponding masks. Training uses the `images` directories.

```text
data/
├── COVID/images/
├── Normal/images/
├── Lung_Opacity/images/
└── Viral Pneumonia/images/
```

You can use the extracted folder as-is. Pass the directory containing the four category folders to `--data-dir`. The `COVID` folder maps to `covid`. The other three map to `non_covid`, which includes cases with findings such as lung opacity or viral pneumonia.

## 2. Set up the project

Install Python 3.12 and Node.js 22.12 or later. Open a terminal in the project folder and make a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ml.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. For a Linux CPU-only install, you can use these packages in the virtual environment in place of `requirements-ml.txt`.

```bash
python -m pip install -r requirements.txt "scikit-learn>=1.6,<2" "tensorflow-cpu>=2.20,<2.23"
```

## 3. Train the CNN

Start with the Compact CNN. This command reproduces the dataset split and settings for the recorded baseline. The optional `--max-per-category` caps the images drawn from each source category. Omit it to use all available images.

```bash
python -m xray.train --data-dir data --architecture compact-cnn --size 96 --epochs 12 --max-per-category 1250 --batch-size 64
```

1. **Split the data.** The trainer compares file hashes before splitting and removes byte-identical duplicates. It uses a seeded 70% training, 15% validation, and 15% test split stratified by the four original categories. Training class weights give the smaller COVID class more influence in the loss.
2. **Prepare the pixels.** Pillow decodes each image into RGB. The pipeline adds padding to keep the original aspect ratio while resizing to a square. The same decoder and resize function run when the app receives an upload.
3. **Learn the features.** Convolution layers learn small filters that activate on local patterns. ReLU adds nonlinearity. Pooling shrinks the feature maps, so successive layers can combine local patterns into larger features. The Compact CNN averages its final feature maps and sends the result through a dense layer to a two-class softmax head.
4. **Fit and select a checkpoint.** Adam minimizes sparse categorical cross-entropy using integer labels. Small rotations and translations apply during training. Validation loss controls checkpoint selection, learning-rate reduction, and early stopping.
5. **Evaluate the chosen checkpoint.** The trainer reloads the checkpoint with the lowest validation loss and evaluates it on the test split. The report includes the confusion matrix, recall, precision, specificity, balanced accuracy, ROC AUC, and average precision.

The default run writes `artifacts/compact-cnn/model.keras`, `report.json`, and `split.csv`. The manifest records the image path, original category, binary label, and SHA-256 hash for each assigned image. To keep a previous run for comparison, give the next run a different `--run-dir`.

### Try transfer learning

The same trainer has three optional architectures inspired by the original tutorial. ResNet50 uses residual connections. VGG16 stacks standard convolutions. Xception uses depthwise-separable convolutions. Each option starts with an ImageNet backbone, freezes its weights, and trains a new classification head. The saved model includes each backbone's required pixel preprocessing. These runs download the ImageNet weights once.

```bash
python -m xray.train --data-dir data --architecture resnet50 --epochs 8
python -m xray.train --data-dir data --architecture vgg16 --epochs 8
python -m xray.train --data-dir data --architecture xception --epochs 8
```

Use matching seeds and category caps when comparing models. For custom run directories, point `XRAY_ARTIFACTS` at the parent containing directories named `compact-cnn`, `resnet50`, `vgg16`, or `xception`. Restart FastAPI after adding or replacing a checkpoint. [Keras Applications](https://keras.io/api/applications/)

## 4. Run FastAPI and React

Build the frontend, then serve it and the API from one process.

```bash
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn xray.api:app --host 127.0.0.1 --port 8765
```

Open [the local workbench](http://127.0.0.1:8765/). Select **Use reference image** to try the flow, or select a de-identified JPEG or PNG up to 10 MB. A fresh source checkout needs local training to enable the model selector. A local copy with a checkpoint under `artifacts/compact-cnn/` can serve predictions as soon as its dependencies are installed.

For live frontend editing, keep FastAPI on port 8765 and run `npm --prefix frontend run dev` in a second terminal. Vite proxies API calls to FastAPI. The terminal prints Vite's local URL.

## 5. Try the API

| Method | Route | Result |
| --- | --- | --- |
| GET | `/api/health` | API status and count of loaded models |
| GET | `/api/models` | Model identifiers and checkpoint readiness |
| POST | `/api/predict` | Predicted label, two scores, image size, and server processing time |
| GET | `/docs` | Interactive OpenAPI documentation |

```bash
curl -F 'file=@frontend/public/sample-xray.jpg' \
     -F 'model_id=compact-cnn' \
     http://127.0.0.1:8765/api/predict
```

On Windows use `curl.exe`. A prediction scores both categories and returns the one with the larger score. The reference radiograph lets you check the upload and response. Its score is an application example and falls outside the recorded test metrics.

## 6. Interpret the evaluation

See the [recorded baseline](docs/baseline.md) for the split, class-by-class errors, and metrics. Test recall answers how often the model returned the COVID label among images labeled COVID. Specificity measures the corresponding success rate for non-COVID images. Balanced accuracy averages the two and gives each class equal influence.

This experiment uses one public collection and an image-level split. Hash-based deduplication catches byte-identical files. Patient overlap, near-duplicates, and differences in equipment, text markers, or hospitals can still affect the result. Chest X-ray COVID classifiers can learn source artifacts that fail on a different dataset. [Study on shortcut learning in COVID radiographs](https://doi.org/10.1038/s42256-021-00338-7)

## Project files

- `xray/data.py` collects and splits the dataset.
- `xray/images.py` handles shared image decoding and resizing.
- `xray/models.py` builds the CNN and transfer-learning variants.
- `xray/train.py` trains the model and exports the checkpoint and evaluation.
- `xray/api.py` loads available models and serves predictions.
- `frontend/` contains the React workbench.

## Credits

- Project inspiration. [Detecting COVID-19 From Chest X-Ray Images using CNN](https://www.geeksforgeeks.org/deep-learning/detecting-covid-19-from-chest-x-ray-images-using-cnn/)
- Training collection and original publications. [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
- Reference radiograph by Mikael Häggström, resized for the viewer, CC0. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg)
