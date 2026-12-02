"""e24 的分环境 DR、延迟和按动作帧施加的外力。"""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from supermimic.config import EnvCfg
from supermimic.envs.e24_randomization import E24Randomization


def _model():
    joints = ["waist_roll_joint", *[f"extra{i}" for i in range(28)]]
    links = "".join(f'<body><joint name="{name}"/><geom size=".05"/></body>' for name in joints)
    feet = "".join(f'<geom name="{side}_foot{i}_collision" size=".01"/>'
                   for side in ("left", "right") for i in range(1, 8))
    drives = "".join(f'<position name="{name}" joint="{name}" kp="30" kv="2"/>' for name in joints)
    xml = f'<mujoco><worldbody><body name="pelvis"><freejoint/><geom size=".12"/><body name="torso_link"><geom size=".1"/>{feet}{links}</body></body></worldbody><actuator>{drives}</actuator></mujoco>'
    return mujoco.MjModel.from_xml_string(xml)


def _cfg():
    return EnvCfg(dr_kp_range=(.8, 1.2), dr_torso_mass_add=(0., 2.5),
                  dr_waist_roll_damping=(0., 3.6), dr_waist_roll_friction=(0., 2.),
                  dr_action_delay_substeps=4, dr_push_prob=1., dr_push_clips=("dance",),
                  dr_push_frames=(7, 7), dr_push_steps=(2, 2))


def test_cpu_randomization_reset_and_delayed_wrench():
    torch.manual_seed(42)
    m = _model()
    dr = E24Randomization(_cfg(), m, 3, "cpu")
    models = dr.bind_cpu()
    xi = torch.zeros(3, 33)
    dr.reset(torch.arange(3), xi)
    com = xi[:, 30:].clone()
    gain = models[0].actuator_gainprm.copy()
    original = xi[0].clone()
    difference = .0
    for i, model in enumerate(models):
        assert .3 <= xi[i, 0] <= 1.2
        assert torch.all(xi[i, 1:30].abs() <= .01)
        np.testing.assert_allclose(model.geom_friction[dr.feet, 0], xi[i, 0])
        np.testing.assert_allclose(model.body_ipos[dr.torso] - m.body_ipos[dr.torso], com[i], atol=1e-8)
        assert 0 < model.body_mass[dr.torso] - m.body_mass[dr.torso] < 2.5
        assert 0 < model.dof_damping[dr.waist] < 3.6 and 0 < model.dof_frictionloss[dr.waist] < 2.
        difference += np.linalg.norm(model.dof_invweight0 - m.dof_invweight0)
        np.testing.assert_allclose(model.actuator_biasprm[:, 1], -model.actuator_gainprm[:, 0])
        np.testing.assert_allclose(model.actuator_biasprm[:, 2], -2.)
    assert difference > 0 and not np.allclose(gain, models[1].actuator_gainprm)
    dr.reset(torch.tensor([1]), xi)
    torch.testing.assert_close(xi[:, 30:], com)
    torch.testing.assert_close(original, xi[0])
    np.testing.assert_array_equal(gain, models[0].actuator_gainprm)
    library = SimpleNamespace(clips=[SimpleNamespace(name="dance")],
                              frame_clip=torch.zeros(20, dtype=torch.long), clip_start=torch.tensor([0]))
    dr.delay[:] = torch.tensor([0, 2, 4])
    first, second = torch.ones(3, 29), torch.full((3, 29), 2.)
    dr.begin_step(first, torch.tensor([8, 8, 8]), library)
    torch.testing.assert_close(dr.control(0), first - dr.bias)
    assert not dr.wrench.any()  # 上一回合的事件不能泄漏给首次控制步。
    dr.begin_step(second, torch.tensor([9, 9, 9]), library)
    torch.testing.assert_close(dr.wrench, dr.push_value)
    torch.testing.assert_close(dr.control(0)[1:], first[1:] - dr.bias[1:])
    torch.testing.assert_close(dr.control(2)[:2], second[:2] - dr.bias[:2])
    dr.begin_step(second, torch.tensor([10, 10, 10]), library)
    assert not dr.wrench.any()


def test_warp_fields_independent_on_cpu():
    wp = pytest.importorskip("warp")
    mjw = pytest.importorskip("mujoco_warp")
    m = _model()
    with wp.ScopedDevice("cpu"):
        wm = mjw.put_model(m)
        wd = mjw.put_data(m, mujoco.MjData(m), nworld=3, nconmax=8, njmax=96)
        dr = E24Randomization(_cfg(), m, 3, "cpu")
        dr.bind_warp(wm, wd)
        torch.manual_seed(42)
        xi = torch.zeros(3, 33)
        dr.reset(torch.arange(3), xi)
        gain = wp.to_torch(wm.actuator_gainprm)
        torch.testing.assert_close(gain[:, :, 0], -wp.to_torch(wm.actuator_biasprm)[:, :, 1])
        torch.testing.assert_close(wp.to_torch(wm.geom_friction)[:, dr.feet, 0],
                                   xi[:, 0:1].expand(-1, len(dr.feet)))
        for field in (wm.body_mass, wm.body_ipos, wm.dof_invweight0, wm.body_invweight0, wm.body_subtreemass):
            t = wp.to_torch(field)
            assert t.shape[0] == 3 and not torch.equal(t[0], t[1])
        old = gain.clone()
        dr.reset(torch.tensor([1]), xi)
        torch.testing.assert_close(gain[0], old[0])
        assert not torch.equal(gain[1], old[1])
        dr.wrench.copy_(torch.arange(18.).reshape(3, 6))
        dr.apply_warp_wrench()
        torch.testing.assert_close(wp.to_torch(wd.xfrc_applied)[:, dr.pelvis_id], dr.wrench)
