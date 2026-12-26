# Aim a stock VC3D push at one parent control

Two fields can contain the same point at different screen positions. To compare them, start from the zero-based **parent row and column**. In each field subtract `grid_origin_rc`, read that control's local XYZ and add `origin_xyz` to verify that it recovers the same original point exactly. Leave all reference coordinates unchanged.

## Reproduce the aiming operation

[aim_push.py](aim_push.py) is a client for the [stock VC3D bridge](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/agent_bridge/SPEC.md). It uses a local Unix socket. The client does not provide isolation. Use a **disposable copy** of a trusted project, a fresh profile and a private session. Keep the bridge socket in an owner-only local directory. The bridge gives control over VC3D to anyone who can use that socket. Do not forward it or use a session containing other work.

For example, take the [earlier PHerc0211 exercise](GESTURE.md) and prepare the locator field centered at (51, 8). These are development coordinates. In an isolated Linux session with the [pinned build](FIELD_DESKTOP.md), set `field` to the working copy, `project` to its absolute `PHerc0211.vcproj` path and `sock` to a new private socket path. Launch the application with the following options.

```bash
VC3D --project "$project" --agent-bridge-name "$sock"
```

Activate the single surface, focus the segmentation viewer, fit it with **Ctrl+0**, enable ordinary segmentation editing and fit again. Keep other clients and user input idle. Run the client in a second shell with the same variables, from this checkout with the [Python requirements](requirements.txt) installed. When using a sandbox, pass the project path visible inside VC3D, and the field and socket paths visible to the client.

```bash
python aim_push.py "$field" 51 6 --project "$project" --socket "$sock"
```

This moves the pointer without clicking. Check that `target_local_rc` is `[4, 2]`. To issue one actual push, run the same command **once** with `--push` appended. It repeats the position check before sending the push. VC3D may autosave. A communication error can occur after the application receives a command, so inspect the session before doing anything further. Save, close the project cleanly and use the [field return procedure](FIELD_KIT.md) to check the result. Preserve the database and any sidecars. Inspect the edge before opting in to `--include-rim`.

## How the recorded pushes were made

Each pair used a fresh, network-isolated Linux process with private Xvfb (1600 × 1040), software rendering and the official x86-64 VC3D AppImage `54e1f07-2026-12-25`. Both working projects were copies. The surface was bound, writable and active. Before editing, an untrimmed export and the pristine store had to match all 81 original XYZ triples and their frame. The target had to be strictly inside both 9 × 9 fields. Method order alternated by pair. We made one attempt per field.

1. In the fitted segmentation viewer, send `canvas.drag` with button `none`, space `volume`, one step, and both endpoints set to the requested local XYZ. The [stock handler](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/agent_bridge/AgentBridgeHandlers_editing.cpp#L899-L962) projects this point to the surface view and dispatches a mouse move.
2. Sample that scene position using `canvas.get_cursor_volume_point`. Require both the move response and the sampled XYZ to be within 0.001 level-zero CT voxel of the original local point in Euclidean distance. Record the sampled position, scene coordinates and surface normal.
3. Send `segmentation.push_pull.start` with direction `push` and `alpha=false`, then `segmentation.push_pull.stop`. Use two newline-terminated JSON-RPC requests in one write to one socket. Keep the default brush and insert no delay. Confirm both replies. The recorded `pulse_ms` includes communication and handling time. It does not measure active brush time.
4. Save, switch projects, reopen and export with `validOnly=false`. Check the untrimmed XYZ against the closed store. Apply [field_return.py](field_return.py) separately to each with and without the rim option. Check identical decisions, exact parent hashes on success, all holes and every position outside the field.

## How a stock push depends on scale

The [editing panel](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/segmentation/panels/SegmentationEditingPanel.hpp#L105) starts with a multiplier of 4. A [saved setting](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/segmentation/panels/SegmentationEditingPanel.cpp#L665-L666) can override it. The [non-alpha operation](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/segmentation/tools/SegmentationPushPullTool.cpp#L689-L700) moves the center along the surface normal by that multiplier times [gridStepWorld](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/segmentation/SegmentationModule.cpp#L2294-L2316). On the surfaces here, this is [the mean of the two absolute scale entries](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/segmentation/SegmentationModule.cpp#L60-L66) in the active geometry.

For example, two scale entries of 0.05 predict a 0.20 voxel step. PHerc0139 has entries of about 0.048780742, predicting 0.195123 voxel. That falls outside the fixed 0.20 ± 0.001 criterion even when both measured movements agree. The classification below uses the original threshold for every scroll. Do not use the pitch in micrometers in place of these scale entries.

## Verify what moved

In [strokes.json](results/aim/strokes.json), `target_local_xyz` is the requested position before editing, `hover_xyz` is the second readback and `target_delta_xyz` is the measured movement. `edited_xyz_le_f32` is base64 of row-major 9 × 9 × 3 little-endian float32 local XYZ. Each recorded edit can be checked with [gesture_replay.replay](gesture_replay.py) against the released parent grids without launching VC3D or reading CT. Replaying the geometry cannot independently confirm what happened inside the GUI.

We measured local differences in float64 before rounding the returned parent to float32. `single_step` requires the requested control to be the unique displacement maximum and its length to be within 0.001 voxel of 0.20. Compare directions against the sampled normal and an independent unit normal from the unedited controls, using the centered column difference crossed with the centered row difference. These cosines are descriptive. Two individually qualifying steps count as matched only if the norm of the difference of their local target displacement vectors is at most 0.001 voxel. `success` retains the earlier return criterion independently of the step size. `aimed_success` also requires the individual step criterion.

In development on PHerc0211 (51, 6), four trials and a final client check gave byte-identical edited grids within each placement. Nearest moved 77 controls including 28 on the rim. Locator moved 68 including 21 on the rim. Their target displacements differed by 0.000003815 voxel, yet the largest rim movement was greater with the locator (0.121 versus 0.065 voxel). Other timings changed the step size. A matched target does not imply identical surrounding edits, sheet identity or tracing accuracy.

The [Vesuvius Challenge and contributors](DATA.md) provided the scans and surfaces. The transferred local coordinates and test edits are CC BY-NC 4.0 derivatives. OpenAI Codex agents conducted the automated tests. This code and guide use the [MIT license](LICENSE).
