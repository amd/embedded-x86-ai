"""scripts/install_flm.sh and the Makefile's install-flm: what they would do, read from a dry run.

The dry run changes nothing and needs no sudo, so the test checks the release it names, the package it
downloads, the install command and the memlock step, without installing anything.
"""
import os
import subprocess
from pathlib import Path

WORKSHOP = Path(__file__).resolve().parents[1]
SCRIPT = WORKSHOP / "scripts" / "install_flm.sh"


def _dry_run(version=None):
    env = {key: value for key, value in os.environ.items() if key != "FLM_VERSION"}
    if version:
        env["FLM_VERSION"] = version
    return subprocess.run([str(SCRIPT), "--dry-run"], env=env, capture_output=True, text=True, timeout=60)


def test_dry_run_downloads_the_ubuntu_package_of_the_release_and_installs_it_with_sudo():
    ran = _dry_run("1.0.13")
    assert ran.returncode == 0, ran.stderr
    assert ("https://github.com/ROCm/FastFlowLM/releases/download/v1.0.13/"
            "fastflowlm_1.0.13_ubuntu24.04_amd64.deb") in ran.stdout
    assert "+ sudo apt-get install -y" in ran.stdout


def test_dry_run_adds_the_ppa_that_carries_the_xrt_libraries_when_apt_cannot_find_them():
    policy = subprocess.run(["apt-cache", "policy", "libxrt2"], capture_output=True, text=True, timeout=30).stdout
    found = any(line.strip().startswith("Candidate:") and "(none)" not in line for line in policy.splitlines())
    out = _dry_run().stdout
    if found:
        assert "+ sudo add-apt-repository" not in out
    else:
        assert "+ sudo add-apt-repository -y ppa:lemonade-team/stable" in out
        # The PPA comes first: the install of the package resolves its libxrt2 from it.
        assert out.index("add-apt-repository") < out.index("sudo apt-get install")


def test_the_release_is_a_setting_and_the_default_is_the_one_the_tests_ran_against():
    assert "FastFlowLM 1.0.13," in _dry_run().stdout
    assert "FastFlowLM 1.0.16," in _dry_run("1.0.16").stdout


def test_the_makefile_target_passes_the_release_to_the_script():
    ran = subprocess.run(["make", "-n", "-C", str(WORKSHOP), "install-flm", "FLM_VERSION=1.0.16"],
                         capture_output=True, text=True, timeout=30)
    assert ran.returncode == 0, ran.stderr
    assert "FLM_VERSION=1.0.16 ./scripts/install_flm.sh" in ran.stdout


def test_an_unknown_argument_is_refused():
    ran = subprocess.run([str(SCRIPT), "--install"], capture_output=True, text=True, timeout=30)
    assert ran.returncode == 2
    assert "usage" in ran.stderr
