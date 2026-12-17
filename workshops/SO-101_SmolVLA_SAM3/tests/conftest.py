"""The tests give the same result wherever they are started.

A program that VS Code or Cursor starts itself (a kernel, an agent's shell) carries the editor's
variables, and by them the live view decides how a cell shows it (``demo_page.by_kernel_connection``).
A shell in the editor's terminal carries none of them. So that a run does not depend on which of the
two started it, the variables are taken out of this process before any test runs; the kernels and the
programs the tests start inherit that. A test of the view in an editor's kernel sets the variable for
the kernel it starts (tests/test_demo_view_in_an_editors_kernel.py).
"""

import os

from so101_smolvla_sam3.demo_page import EDITOR_ENVS

for _name in EDITOR_ENVS:
    os.environ.pop(_name, None)
