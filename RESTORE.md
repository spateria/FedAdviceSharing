# Restoring the large files from the GitHub release

Everything git ignores (trained agents, graph dumps, own recordings, fed_growth data; about 47 GB) is attached to the release `checkpoints-2026-12-26` as tar parts of at most 1.9 GB, named `<label>.tar.part.aa`, `.ab`, ... Labels: `results_<setting>` for each folder under `subgoal_teaching/results/` (msgpack, npz, pkl files only; the JSON results are in git), `data_bodyworld` (own two-door recordings), `fed_growth_data`. `release_manifest.txt` lists every part with its size and sha256.

From the repository root:

```
# one label
L=results_region_rel
gh release download checkpoints-2026-12-26 -R spateria/FedAdviceSharing -p "$L.tar.part.*"
sha256sum -c <(grep "^$L" release_manifest.txt | awk '{print $3"  "$1}')
cat $L.tar.part.* | tar -xf -      # paths are relative to the repository root
rm $L.tar.part.*
```

Without the gh CLI, each part is at `https://github.com/spateria/FedAdviceSharing/releases/download/checkpoints-2026-12-26/<name>`. To restore everything, loop over the labels in `release_manifest.txt`. The OGBench datasets (5.2 GB) are public and download on first use; they are not in the release. See `SETUP.md` for the environments and the OGBench code.
