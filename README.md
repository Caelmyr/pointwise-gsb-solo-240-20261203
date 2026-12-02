# FluxGarnet

FluxGarnet is a local workbench for measuring the signed perpendicular component of magnetic induction from matched magneto-optical indicator images. An operator can inspect the untouched sensor and independent support arrays, establish the quantitative film interval from known standards, and follow the same native site through both branches of a field cycle. Each saved finding carries its exact originals, parameters, support reasons, and independent replay.

## Run locally

Run `./start.sh` from this directory and open [FluxGarnet](http://127.0.0.1:20643). To use another loopback port, set `FLUXGARNET_HOST_PORT` before starting. `./start.sh stop` stops the workbench. The named volume `fluxgarnet-243-data` holds the source and finding library.

The source uses Python 3.11 and exact versions in [requirements.lock](requirements.lock). For an offline build, put the packages and their platform wheels in `.wheelhouse`, then run `docker build --network none -t fluxgarnet:243 .` and `docker compose up --no-build -d --wait`. The ordinary build downloads those exact package versions when the wheelhouse is empty.

## Read a field cycle

1. Open **Field cycle and independent return**. The initial case contains separate dark and open exposures, fifteen indicator standards from −56 to 56 mT including two held-out witnesses, both directions of an applied-field cycle, and independent beginning and ending blank readings. Plateau standards, fitted standards and held-out witnesses serve distinct measurement roles.
2. Pick a physical observation on the left. Toggle **Original** or **Support**, then click a detector cell for its ADC reading, mask coverage, and physical coordinate. Choose **Measured indicator-film calibration** from **Operation** and run it to check the valid interval and withheld standards.
3. Choose **Signed perpendicular induction** to read Bz in mT and its interval on native sites. Above-range and absent detector sites carry flags through every result. Use **Signed magnetic flux** for a defined cell region or **Camera versus film range** to compare sensor and film limits.
4. Choose **Ascending and descending field loop**, **Local zero-crossing and separation**, or **Zero applied field and branch history** to inspect actual sequence evidence. The observed sample rows identify both original images. **Independent same-condition field return** uses the separate return case in the selector and recalibrates it from its own standards.
5. Save results through **Save finding**. The **Saved findings** page can reopen each map, issue a CSV or numerical ZIP, and recompute it directly from the stored originals. **Source exchange** checks a ZIP of separate detector and mask sources or verifies and restores a saved evidence archive. From the result layer menu, export the full numerical native-grid CSV including unavailable reasons.

## Operations

| Operation | Result |
| --- | --- |
| Paired analyzer acquisition audit | Independent sensor references, balanced intensity and phase, native support, and a timeline of recorded fields |
| Measured indicator-film calibration | Sign, zero offset, response slope, withheld witness errors, accepted quantitative limits, and witnessed film plateaus |
| Signed perpendicular induction | Original-grid Bz and interval in mT, with per-site unavailable reasons |
| Camera versus film range | Detector clips, transducer plateaus, calibrated sites, and held-out validation availability |
| Signed magnetic flux | Net, positive, and negative contributions in nWb with propagated bounds and measured coverage |
| Polarity patches and witnessed reversal | Connected sign-consistent regions and observed reversals between two images |
| Ascending and descending field loop | Actual branch readings and closed shared-support interval in a specified physical region |
| Local zero-crossing and separation | Observed zero brackets and branch separation at the original detector sites |
| Zero applied field and branch history | Separately recorded branch-dependent remanent field and polarity |
| Series-opposed pickup winding | Realizable two-lobe single-turn winding, bounded flux change, signed open-circuit terminal voltage in nV and a scaled planar winding drawing |
| Independent terminal-meter return check | Independent R27 terminal meter calibrated from its own references, compared with the adopted winding prediction |
| Independent same-condition field return | Difference bounds and a finding based on experimentally matched histories, indicator, and native grid |

Separate stand-off and small-signal teaching studies exercise additional physical readouts in **Verify**. A native section or detector check remains available from **Sources**. An optional JSON settings pane accepts a native detector rectangle such as `{"roi":[19,15,43,36]}` (left, top, right and bottom, with right and bottom excluded). An original field section accepts `{"start":[8,32],"end":[80,32]}`. The stand-off read accepts `{"wavelength_mm":0.072}` and the modulation read accepts `{"frequency_hz":1,"sequence_id":"ac-strong"}`.

## Source and units

All included teaching cases are labeled **SYNTHETIC DATA**. They are deterministic simulated original exposures with separately generated masks and are supplied for workflow checks and numerical ground truth. Real acquisition input uses a manifest declaring `source_kind: recorded` and a meaningful source description. A source label records the author's declaration. Each case must provide a single physical detector grid, its mm pitch and origin, its field indicator and serial identity, a true ADC interval, independent dark/open frames and both analyzer images for each acquisition. For input examples, download the native ZIP and the corresponding source packet from the teaching study. The native ZIP supports up to 28 MiB, 128 original frames, and 80,000 cells per frame. Store unsigned 16-bit PNG for each sensor frame and an independent one-channel 8-bit PNG of the same shape for each validity mask. The manifest records both SHA-256 values, the signed analyzer angles, purpose, external field, branch and clock, plus known standards and held-out flags where applicable. Image rows increase downwards from the declared native origin.

The paired reflected-light readings use a declared ±45° analyzer convention and independently measured dark/open reference. For a linear analyzer, angular perturbation gives a normalized difference `sin(2θ)` under balanced illumination. Recover the monotone phase with arcsine, subtract the zero-offset response, then fit the signed perpendicular induction against independent Bz standards. Optical phase includes the acquisition geometry and is calibrated as measured. Strong in-plane field, untracked probe memory, altered indicator geometry or inadequate anchors can invalidate the simple response and should be controlled by the operator. The quantitative working interval is validated and bounded; plateau sites are censored. Laboratory sources document the film/measurement principle and saturation. [Uehara et al., 2010](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2009GC002653) · [Magneto-optical indicator-equivalent field and loop measurements, 2024](https://www.nature.com/articles/s41598-024-74684-y) · [Bobyl et al., 2007](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2006jb004305)

Bz is the measured normal induction at the indicator surface. Known applied μ₀H is expressed in mT and retains its separate measured identity. Flux uses mT·mm², equal to nWb, integrated over supported cell areas. A bracketed change of sign in local indicator-surface Bz is a local effective crossing. The magnetic loop integral is reported in mT² using the common applied-field range. Intrinsic specimen coercivity, volume magnetic loss, and depth-resolved field are outside the measurement represented by these surface values.

## Pickup-coil workbench (two-lobe series opposition)

The teaching inputs in `data/pickup-coil-inputs` (D14 field cycle, R27 independent return with a terminal-meter frame, `work-card.json` and `jig.svg`) drive two operations on the same workbench without a new acquisition format:

- **Series-opposed pickup winding** (`pickup-winding`) builds one nonempty simple closed contour per 4×4 post board, each passing through its own feed post along horizontal/vertical post edges. A lobe may enclose only 8×8 post faces whose native cells are calibrated at **both** endpoint photos (`up-n12` at 34 s and `up-p12` at 50 s). Masked or out-of-range cells keep their original absence reason and invalidate the face — they are never treated as zero. Set `{"design":"max-guaranteed"}` for the largest guaranteed-signal pair, `{"design":"equal-area"}` for the best pair with zero uniform-field common-mode pickup, or `{"design":"custom","winding":{"left_faces":[...],"right_faces":[...]}}` for explicit faces. The result reports per-lobe bounded flux change in nWb, the open-circuit interval-average `U=(ΔΦ_left−ΔΦ_right)/16` in nV, the uniform `+1 mT/s` common-mode pickup in nV, the ordered post cycles with physical coordinates, and native-grid layers. A scaled `…/winding.svg` drawing shows every wire segment, enclosed area, excluded faces with their unmeasured reason, winding direction, the fixed bridge, terminal polarity and the nV value.
- **Independent terminal-meter return check** (`meter-return`) needs the R27 archive as the second capture. The `terminal-meter` registration frame is read electrically and calibrated from its own zero (8,8) and positive (16,8, 0.2 nV) references with ±0.5 code quantization carried into every interval; it is never converted with film calibration. The assembly terminal at (24,8) is compared with the adopted winding's predicted interval. Disjoint intervals are reported as `physical-mismatch`; missing or unresolved references prevent signing. The R27 film visit is independently recalibrated and the adopted faces are re-checked for support.

Both results save through **Save finding**, survive restart/download, recompute via **Recompute from originals**, and exchange through the evidence ZIP. The meter reads electrical terminals, so field-map similarity cannot substitute for terminal-voltage agreement.
