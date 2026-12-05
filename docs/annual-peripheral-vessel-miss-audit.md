# Annual peripheral vessel miss audit

## Decision

The weight-only retraining arm did not meet the trigger for training.
Four of eight reviewed examples had visible vessel signal that the frozen
forecast centerline scorer missed, three had uncertain local correspondence,
and one became fainter. The forecast generally retained the vessel signal
in this review. No CUDA training or tiled inference was run. The demo
checkpoint and reserved cohorts were left intact.

## Method and limits

Reviewed one deterministic example in each of eight previously inspected
annual development patches. Eligible examples were native follow-up
automatic vessel centerline points at least 35 mm lateral from the patch
center, within 2 mm of copy-forward and more than 2 mm from the preservation
forecast centerline. The audit selected the middle eligible point by
physical superior-inferior coordinate in each case. It compared aligned
copy-forward, forecast and follow-up CT in axial and coronal planes with
the same display window. Existing automatic masks defined the misses.
There were 862 eligible points, with 8 visually reviewed and 0 cases excluded.

Visible means the CT still shows a traceable vessel while the automatic
2 mm centerline match failed. This includes segmentation or centerline
geometry errors. Uncertain examples cannot distinguish registration from
interval anatomy differences. This is a small descriptive review and
cannot estimate how common each cause is across all missed branches.
Independent exact-series branch-change labels were unavailable. Change
preservation remains unmeasured.

Next test the segmenter and local alignment on clear matching branches
before changing vessel loss. Use independent exact-series landmarks or
vessel annotations where available to adjudicate uncertain matches.

Reproduce from the frozen local caches with
`python -m src.audit_vessel_misses`. The matched slice sheet and point-level
review stay local.
