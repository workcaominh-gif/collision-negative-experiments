# Third-party work and data

| Item | Licence | Use here |
|---|---|---|
| Nexar collision prediction dataset (HF `nexar-ai/nexar_collision_prediction`) | Nexar Open Data License; cite: Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction | training and test data of every experiment; no clips included |
| BADAS-Open (Nexar) | Apache-2.0 | teacher for the distilled student; scored as a baseline in experiment 5; code imported from a separate checkout, not copied |
| VideoMAE V2 (OpenGVLab) | not checked here (unverified) | ViT-S backbone and K710 weights loaded at run time; `common/fcw_student.py` imports its `modeling_finetune.py` from a separate checkout |
| openpilot (comma.ai) | MIT | driving vision ONNX model downloaded by URL in experiment 2; no openpilot code is copied |
| DADA-2000 | licence not stated on its page (unverified) | crash clips in experiment 7; none included |
| CAP / MM-AU | CC BY-NC 4.0 per the dataset page (unverified here) | crash clips in experiment 7; none included |
| MOTOR (IIIT-H) | CC BY-NC per the project note | motorbike clips in experiment 5; none included |
| NVIDIA PhysicalAI SDG-Warehouse, CycleCrash | not checked (unverified) | forklift and rider clips in experiment 5; none included |
| BDD100K, D2-City, K710 | not checked (unverified) | extra normal clips and pretraining in experiments 1 and 3; none included |
| nuScenes (CC BY-NC-SA 4.0), GaussianWorld | nuScenes licence per its site; GaussianWorld not checked | the 3D world model behind experiment 6 was trained on nuScenes; `wm3d_extract.py` imports GaussianWorld code from a separate checkout; nothing included |
| Vietnamese dashcam videos | third-party public videos | only aggregate counts and metrics are published; no footage, frames, links or channel names |

The code in this repo is MIT (see `LICENSE`).
