from so101_smolvla_sam3.expert import Expert
from so101_smolvla_sam3.sim import HOLD_STEPS, ArmSim


def test_expert_places_cube_and_holds():
    sim = ArmSim()
    try:
        expert = Expert(sim)
        assert expert.run((0.302, -0.037), azimuth=0.0) is True
        assert sim.in_box()
        assert HOLD_STEPS == int(round(1.5 * 480))
    finally:
        sim.close()
