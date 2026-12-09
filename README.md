# CoE: Alzheimer's MRI Impairment Classifier

- `Tran10/`: backend. Training/evaluation notebook (`code.ipynb`), the three trained ensemble models (`model_seed_{7,42,100}.keras`) and the train/test dataset.
- `neuroscan-ui/`: web frontend for the backend. See [`neuroscan-ui/README.md`](neuroscan-ui/README.md).

## Quick start

```sh
cd neuroscan-ui
python3 -m venv --system-site-packages .venv   # needs TensorFlow 2.17 installed
.venv/bin/pip install "tf-keras~=2.17.0" reportlab
./run.sh                                       # → http://127.0.0.1:8000
```

Research prototype. Not for clinical diagnosis.
