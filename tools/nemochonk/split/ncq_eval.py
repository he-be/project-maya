"""Decode-speed check for profiles: the 4 code questions (ncq_code.py) then the 5 chat questions (ncq_mx.py), one load."""
import runpy, os
here = os.path.dirname(os.path.abspath(__file__))
runpy.run_path(os.path.join(here, "ncq_code.py"))
runpy.run_path(os.path.join(here, "ncq_mx.py"))
