Additional checks on the delivered validated spectra and fixed-template analysis.
These do not replace raw detector reductions or the original reproducibility ZIP.
To reproduce, extract TOI270_Full_Validation_Reproducibility.zip, copy review_extra.py
and review_influence.py from this directory into validatedrepro/val, and run both
from the same Python environment as in the original README (NumPy, SciPy, Pandas,
Matplotlib; retrieval opacity cache and source files in original ZIP).
Outputs are generated in validatedrepro/val/review_extra.
The timestamp check uses the exact archived integration-table time arrays, and
the existing broadband geometry and local linearized wild-bootstrap draws.
The bin influence check repeats the 2023-only template training deterministically,
then leaves out every possible combination of one or two 2024 target-window
channels without refitting either atmospheric template to the held-out data.
