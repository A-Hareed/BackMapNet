# BackMapNet

BackMapNet reconstructs all-atom coordinates from coarse-grained (CG) protein structures.
The prediction workflow uses the selected backbone and sidechain
models, followed by global-CG stereochemical correction. Restrained energy
minimisation is optional.

A preprint describing BackMapNet is available on ChemRxiv: **“Generalised Protein BackMapper Using Machine Learning Models”** — [ChemRxiv preprint](https://doi.org/10.26434/chemrxiv.15004975/v1).

![BackMapNet workflow](Framework_labelled.png)

## Install or update

Extract the update ZIP directly into the BackMapNet checkout. The files
`BackMapNet.sh`, `README.md`, and the `weights/` directory belong at the repo
root. The archive overlays updated files at their existing paths and adds
runtime files at new paths.

The pipeline uses the sidechain checkpoint
`weights/ckpt_epoch_SINGLE_BASE_37_147.keras` and Ramachandran prior
`weights/RamachandranEval_prors.npy` already tracked in the repository. The
update supplies the current backbone checkpoint under `weights/`.

With Python 3.11 active, run these commands from the repository root:

```bash
python -m pip install -r requirements-inference.txt
bash BackMapNet.sh check-env
```

## Predict and correct

```bash
bash BackMapNet.sh predict \
  --cg-pdb-file /path/to/CG_frame_96.pdb --output results_96

bash BackMapNet.sh predict \
  --cg-pdb-dir "/path/to/CG structures" --output results_all --jobs 8
```

Directory input accepts any `.pdb` filename, including uppercase extensions
and names with spaces. Each file must contain one CG model. Use frames with the
same protein and CG atom mapping in each directory run.

Files named `CG_frame_<index>.pdb` keep their indices. Other filenames are sorted
using natural numeric order (for example, `snapshot 2.PDB` before `snapshot 10.pdb`)
and numbered from zero, or after the highest existing index in a mixed directory.
The input files keep their original names. `input_frames.json` and
`frame_manifest.jsonl` map the original paths to the exported frame indices.

Use `--frame-range` to select frame indices and `--pdb-glob 'traj_*.pdb'` to
select a subset of PDBs by filename before indices are assigned.

Use `--chain-lengths 100,98` if automatic chain splitting needs an override.

The correction runs automatically. Check `frame_manifest.jsonl` and
`needs_minimization.txt` in the output directory for frames that require further
geometry review. Exported predictions are in `predicted/`.

## Optional minimisation and validation

Install OpenMM, PDBFixer and CCTBX in the runtime environment, or create the
separate environments specified below:

```bash
conda env create -f environment-stereo.yml
conda env create -f environment-validation.yml
```

With the inference environment still active, supply the Python executables from
those environments:

```bash
bash BackMapNet.sh check-env --with-minimization \
  --stereo-python /path/to/bm-stereo/bin/python \
  --validation-python /path/to/cctbx-env/bin/python

bash BackMapNet.sh minimize \
  --input results_96/predicted/frame_BackMapNet_V3_96.pdb --output relaxed_96 \
  --stereo-python /path/to/bm-stereo/bin/python \
  --validation-python /path/to/cctbx-env/bin/python
```

Use `predict --minimize` to run both in one command. Fast mode defaults to
300 L-BFGS iterations, a soft 120-second optimiser budget, and a 0.25 Å
heavy-atom movement guard relative to the prediction. Final MolProbity
validation runs after optimisation. Use `--minimize-mode full` for the original
all-pairs protocol with Probe contact guides.

Review `minimization_summary.json` and `minimization_needs_review.txt` after
relaxation. `RELAXED_REVIEW_REQUIRED` indicates that the numerical convergence
threshold was not reached. The output directory must be new or empty.

See [data provenance](DATA_SOURCES.md) and [file checksums](MANIFEST.json).

## Atomic Mapping Specification
This section defines the atom ordering used by reconstruction and PDB writing.

### Backbone mapping
Per residue:

| CG feature | Reconstructed atoms | Atom order |
| --- | --- | --- |
| `BB` bead | Backbone heavy atoms | `N, CA, C, O` |

### Side-chain mapping
Per residue, side-chain heavy atoms are produced in this fixed order:

| Residue | Side-chain atom order |
| --- | --- |
| ALA | `CB` |
| ARG | `CB, CG, CD, NE, CZ, NH1, NH2` |
| ASN | `CB, CG, OD1, ND2` |
| ASP | `CB, CG, OD1, OD2` |
| CYS | `CB, SG` |
| GLN | `CB, CG, CD, OE1, NE2` |
| GLU | `CB, CG, CD, OE1, OE2` |
| GLY | *(no side-chain atoms)* |
| HIS | `CB, CG, ND1, CE1, NE2, CD2` |
| ILE | `CB, CG2, CG1, CD` |
| LEU | `CB, CG, CD1, CD2` |
| LYS | `CB, CG, CD, CE, NZ` |
| MET | `CB, CG, SD, CE` |
| PHE | `CB, CG, CD1, CE1, CZ, CE2, CD2` |
| PRO | `CD, CG, CB` |
| SER | `CB, OG` |
| THR | `CB, CG2, OG1` |
| TRP | `CB, CG, CD1, NE1, CE2, CZ2, CH2, CZ3, CE3, CD2` |
| TYR | `CB, CG, CD1, CE1, CZ, OH, CE2, CD2` |
| VAL | `CB, CG1, CG2` |

### Final merged array order
In `combined_<PDB>_*.npy`, each residue is assembled as:

1. Backbone atoms: `N, CA, C, O`
2. Side-chain atoms: residue-specific order from the table above


## License
This project is licensed under the MIT License.
You may use, copy, modify, merge, publish, distribute, sublicense, and/or sell this software, provided the copyright notice and license text are included in copies or substantial portions.
