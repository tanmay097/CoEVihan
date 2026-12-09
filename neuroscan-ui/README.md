# NeuroScan UI

Web frontend for the Tran10 Alzheimer's MRI ensemble. The backend (`../Tran10`: notebook + `model_seed_*.keras`) is used read-only and never modified.

## Run

```sh
./run.sh
# open http://127.0.0.1:8000
```

The first start takes about 30–60 s while the three models load.

- Backend location: `../Tran10` by default. Set `TRAN10_DIR=/path/to/Tran10` to use another copy.
- Port: `PORT=8080 ./run.sh`

## How it works

- `server.py`: stdlib HTTP server. It loads the three saved models through `tf-keras`, because they were saved with Keras 2.15. It mirrors the notebook's inference: same preprocessing, mean of seeds 42/100/7, thresholds `[0.54, 0.48, 0.49]`, the same confidence formula, and Grad-CAM on `conv5_block16_concat` of the seed-42 model.
- `static/`: the frontend (no build step). It covers upload, drag-drop and paste; Input / Grad-CAM / Compare views; a severity scale; class probabilities; per-seed agreement; ordinal internals; test-set samples with ground truth; and session history.
- `.venv/`: inherits the system TensorFlow 2.17 and adds only `tf-keras`.

API: `GET /api/health`, `GET /api/samples`, `POST /api/predict` (raw JPG/PNG bytes as the body).

Research prototype. Not for clinical diagnosis.
