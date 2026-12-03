# LungTwin inference contract v1

The backend can wrap this local CLI. Use a backend-generated input and output path. Keep medical files and model weights on authorized storage. A forecast represents the next annual screening visit on the input CT’s reference grid.

| Field | Definition |
|---|---|
| Input | NPZ with hu (finite float32, Z/Y/X), spacing_xyz (2 mm per axis), origin_xyz in mm, direction_xyz (3×3 LPS direction matrix) |
| Preparation | Convert a single earlier legacy chest CT series with the command below |
| Output | NPZ with identical shape and geometry and a float32 HU forecast clipped to [-1000, 400] |
| Model | Residual 3D U-Net; load a trusted local state-dict checkpoint with weights_only=True and use overlapping sliding windows sized by the checkpoint (48³ for the pilot) |
| Runtime | A 165 × 151 × 151 real CT took 1.93 s for standalone DICOM preparation and 4.77 s for the expanded checkpoint command, including process startup and NPZ output. Forecast peak CUDA memory was 45.9 MiB allocated and 54 MiB reserved on the 3060 Ti. Transfer and UI rendering are additional. |
| Error | Nonzero CLI exit. Use a fresh job directory, surface a generic job failure and discard any partial output. Keep internal stack traces and filesystem paths out of external responses. |
| Mock | Same output schema, copies the clipped earlier volume, and is labeled mock by the wrapper |

~~~powershell
.\.venv\Scripts\python.exe -m src.preprocess --dicom .\one_earlier_series --output input.npz
.\.venv\Scripts\python.exe -m src.model input.npz mock.npz --mock --device cpu
.\.venv\Scripts\python.exe -m src.model input.npz forecast.npz --checkpoint models/expanded.pt --device cuda
~~~

The smoke command generates compatible synthetic input and mock output under reports/smoke. Suggested wrapper request:

~~~json
{"contract_version":1,"input_ref":"job-001/input.npz","mode":"mock"}
~~~

See [sample response](mock-response.json). The references are relative to the backend's job storage and the mode is explicit so the live demo can label mock output.

Use the synthetic input fixture to exercise the real checkpoint without sending a CT. Run the same model command with the held-out T0 on the authorized demo machine. A T1, when available, is displayed separately after target registration and is never passed to the model. Preserve XYZ geometry when rendering Z/Y/X. Use one independent job directory for each request.

The measured real case fits the demo without cropping. Show a running state while the model job is active and label mock output separately. Keep the viewer synchronized to the same voxel indices across T0, forecast and aligned T1.

Transfer only the checkpoint and the synthetic fixture through a private team channel with access controls. Verify the checkpoint SHA-256 after transfer and load it from a backend-controlled path. Keep the real demo volumes and patient manifests on the authorized machine.
