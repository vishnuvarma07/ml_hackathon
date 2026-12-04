# LungTwin UI brief for Vishnu

Keep the existing tri-planar viewer as the main workspace. Add a synchronized 3D comparison that helps the audience orient itself and then inspect the CT at the same location.

```text
LungTwin     Case [select]     Research demo                  Run forecast

Time         Baseline | 3 mo (unavailable) | 6 mo (unavailable) | 12 mo
View         CT slices | 3D + slices          [Copy-forward] [Change overlay]

                   Earlier CT        12-month forecast       Actual follow-up
CT mode            Axial              Axial                  Axial
                   Coronal            Coronal                Coronal
                   Sagittal           Sagittal               Sagittal

3D + slices         Baseline lungs     Forecast lungs        Actual lungs*
                   Linked CT slice    Linked CT slice        Linked CT slice*

Metrics            Case scores versus copy-forward    Cohort results and counts
* Available for labeled demo cases.
```

### Interaction

- Use discrete timeline stops. Baseline and the annual forecast are available. Keep 3 and 6 months visibly disabled until those horizons have real model outputs and evaluation.
- Start with linked views of earlier CT and forecast. Show the actual follow-up when the case includes it. Keep the existing locked crosshair, window presets, coverage hatching and copy-forward toggle.
- In 3D mode, link camera rotation, pan and zoom across the surfaces. Drag a clipping plane through the 3D views and show the matching CT slice underneath. Keep direction labels visible and provide a single reset for the camera and plane.
- Label the meshes as lung surfaces. Use CT slices to inspect internal findings. Give predicted change a signed HU scale. When actual follow-up exists, offer absolute forecast error with its own scale. Hide forecast error outside follow-up coverage.
- Keep live, precomputed, synthetic and copy-forward states clearly labeled. While a forecast runs, show progress or a running state and leave the earlier CT visible.

### Demo acceptance

Open one authorized real case. Rotate each 3D panel, move a cut plane across a recognizable landmark, and verify it intersects the same physical location in the linked slices. Verify the orientation in all three views and check the uncovered region hatching. Run the real annual checkpoint once, and keep a labeled precomputed case available for the live demo.

Show whole-lung accuracy relative to copy-forward beside the views. Display test counts and keep the whole-lung, surface, and lesion results labeled. New-lesion detection is a measured limitation of the current model. See the [ML experiment status](ML-EXPERIMENT-STATUS.md) and the [integration contract](integration-contract.md).
