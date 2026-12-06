# WildFC Streamlit demonstration

From the repository root, use the existing university virtual environment
with Streamlit 1.68.0 and the Phase 1 dependencies. The app reads the local
experiment directory and reuses Phase 1 detector workers and GPU locks.

```sh
python -m streamlit run streamlit_app.py -- \
  --experiment-dir reports/wildfc_demo --gpu-index 0
```

Open `http://127.0.0.1:8501` on the workstation. The repository configuration
binds to loopback and disables Streamlit usage telemetry. Keep the server
bound to loopback. For an authorized remote workstation, start the app
there and run the following command on your own computer. Replace
`USER@WORKSTATION` with your normal SSH login.

```sh
ssh -N -L 127.0.0.1:8501:127.0.0.1:8501 USER@WORKSTATION
```

Open the same URL on your computer while the tunnel is running. Use a
different local port in the first pair of the SSH forwarding argument if
port 8501 is already taken on your computer.

The uploader accepts a single still JPEG, PNG or WebP up to 16 MiB,
6,000 pixels per side and 16 megapixels. The app uses the original bytes for
inference and a separate, downscaled preview. Uploaded images travel between
the browser and the Streamlit server through the local connection or SSH
tunnel. The app uses a private temporary directory for inference and removes
it when the call finishes. The browser session holds its current detector
results until the input changes or the session ends.

## Automated test commands

```sh
python -m unittest discover -s tests -p test_streamlit_demo.py -v
python -m unittest discover -s tests -p test_inference.py -v
```

## Workstation smoke test

1. Choose one known Real and one known AI-generated image that are already
   local. For a reproducible check, prefer two known examples that Phase 1
   already classifies correctly. Obtain the expected results for each image
   using the same experiment and CUDA index.

   ```sh
   python -m ai_detector.inference /path/to/real.jpg \
     --experiment-dir reports/wildfc_demo --device cuda --gpu-index 0
   python -m ai_detector.inference /path/to/ai-generated.jpg \
     --experiment-dir reports/wildfc_demo --device cuda --gpu-index 0
   ```

2. Launch the app with the command above. Confirm CUDA and RBF SVM are selected.
   Upload the real image, check the preview, and select **Analyze Image**.
   Confirm progress runs through eight detectors and the label, ensemble
   score and eight detector results agree with the CLI to displayed precision.
3. Switch through all six classifiers. Confirm detector results remain visible,
   the ensemble result updates and detector progress does not restart.
   Upload the AI-generated image and confirm the old result clears immediately.
   Analyze it and compare its results with the CLI.
4. Switch execution device and confirm the existing result clears. Return to
   CUDA and confirm no inference starts until **Analyze Image** is selected.
5. Open **Benchmark** and compare the observation count, six classifier rows,
   eight detector rows and RBF SVM confusion matrix with
   `reports/wildfc_demo/ensemble_8/protocol.json` and `metrics.json`.
   These are aggregate held-out metrics. The per-image ensemble score uses
   the score semantics shown in the Analyze Image tab.
6. Upload a damaged image with a supported extension and confirm that an error
   is shown and analysis is unavailable.
