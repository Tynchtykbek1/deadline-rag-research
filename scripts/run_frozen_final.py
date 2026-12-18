"""Run the frozen milestone with its report output path supplied explicitly.

The frozen scripts and freeze.json remain byte-identical. No inference settings
are overridden. The historical report module references an undefined global FINAL
only when markdown-it is installed; binding its existing intended output directory
repairs that export without invalidating frozen code identities.
"""
from pathlib import Path
import final_eval
import final_report

final_report.FINAL = final_eval.FINAL

if __name__ == '__main__':
    final_eval.main()
