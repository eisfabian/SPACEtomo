#!Python
# ===================================================================
# Purpose:      Sorts tilt series MRC stack.
#               More information at http://github.com/eisfabian/SPACEtomo
# Author:       Fabian Eisenstein
# Created:      2025/04/18
# Revision:     v1.3
# Last Change:  2026/12/15: backup mdoc next to stack, sort in place (low memory)
#               2025/04/18: created
# ===================================================================

import shutil
from pathlib import Path
import SPACEtomo.config as config

from SPACEtomo.modules.mrc import MRC
from SPACEtomo.modules.utils import log

def main(file_path: Path, key="TiltAngle"):
    """Sorts tilt series stack."""

    if not file_path or not file_path.exists():
        log(f"ERROR: File does not exist: {file_path}")
        return
    
    mdoc_path = file_path.with_suffix(".mrc.mdoc")
    if not mdoc_path.exists():
        log(f"WARNING: Mdoc file does not exist: {mdoc_path}. Cannot sort {file_path.name}!")
        return

    log(f"Sorting {file_path.name} by {key}...")
    # Back up mdoc next to stack (keep an existing backup, it has the acquisition order if the stack was sorted before)
    backup_path = file_path.parent / (file_path.stem + "_unsorted.mrc.mdoc")
    if backup_path.exists():
        log(f"NOTE: Keeping existing mdoc backup: {backup_path.name}")
    else:
        shutil.copy(mdoc_path, backup_path)

    # Sort stack in place (without loading the whole stack into memory)
    ts_stack = MRC(file_path, lazy=True)
    if not ts_stack.sortStackInPlace(key=key):
        log(f"WARNING: {file_path.name} was not sorted!")
        return

    log(f"NOTE: {file_path.name} was sorted by {key}!")
