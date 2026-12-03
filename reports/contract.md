# LungTwin inference contract v1

The backend can wrap this local CLI. Use a backend-generated input and output path. Keep medical files and model weights on authorized storage. A forecast represents the next annual screening visit on the input CT’s reference grid.

| Field | Definition |
|---|---|
| Input | NPZ with hu (finite float32, Z/Y/X), spacing_xyz (2 mm per axis), origin_xyz in mm, direction_xyz (3×3 LPS direction matrix) |
| Preparation | Convert a single earlier legacy chest CT series with the command below |
| Output | NPZ with identical shape and geometry and a float32 HU forecast clipped to [-1000, 400] |
| Model | Residual 3D U-Net; load a trusted local state-dict checkpoint with weights_only=True and use 48³ sliding windows with overlap |
| Runtime | Depends on grid size and device. Treat inference as an asynchronous job until representative CT timings are measured. |
| Error | Nonzero CLI exit. Keep internal stack traces and filesystem paths out of external responses. |
| Mock | Same output schema, copies the clipped earlier volume, and is labeled mock by the wrapper |

~~~powershell
.\.venv\Scripts\python.exe -m src.preprocess --dicom .\one_earlier_series --output input.npz
.\.venv\Scripts\python.exe -m src.model input.npz mock.npz --mock --device cpu
.\.venv\Scripts\python.exe -m src.model input.npz forecast.npz --checkpoint models/pilot.pt
~~~

The smoke command generates compatible synthetic input and mock output under reports/smoke. Suggested wrapper request:

~~~json
{"contract_version":1,"input_ref":"job-001/input.npz","mode":"mock"}
~~~

See [sample response](mock-response.json). The references are relative to the backend's job storage and the mode is explicit so the live demo can label mock output.
