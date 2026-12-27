# Included scientific data

The deployment preserves the data used by the existing, locally validated workflow:

- Geometry dictionaries and the 20 amino-acid monomer CIF files under
  `python_repair_runtime/`: derived from the CCP4 monomer dictionary, retained
  with the original filenames and coordinate/geometry content.
- Ramachandran/rotamer projection tables and torsion definitions: the existing
  prepared Top8000/CCTBX tables used by the correction runtime.
- `validation_data/molprobity_reference/chem_data/rotarama_data/`: the existing pinned
  official Top8000 reference tables used by CCTBX validation. Upstream:
  https://github.com/rlabduke/reference_data .
- `validation_data/mon_lib/`: the existing CCP4 monomer data used by the validated CCTBX path.
  Upstream: https://www.ysbl.york.ac.uk/~alexei/mon_lib/ .
- The backbone checkpoint in this directory is copied from the current
  deployment. The sidechain checkpoint and Ramachandran prior are shared with
  the existing repository weights. `MANIFEST.json` records their SHA-256 values.

Existing notices within the copied data are preserved. Source identities are
given for provenance.
